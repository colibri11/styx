# Changelog

Все значимые изменения в Styx документируются здесь. Формат —
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
версионирование — [SemVer](https://semver.org/lang/ru/).
`styx-core` и `styx-hermes` версионируются независимо — heading'и помечают
пакет где это неоднозначно (`[1.0.2]`/`[1.0.3]` ниже — релизы `styx-hermes`,
`styx-core` тогда оставался на 1.0.1).

## [v1.0.34] — 2027-01-02

В выпуск входят `styx-core 1.17.0`, `styx-hermes 1.11.6` и плагин OpenClaw `0.9.4` в исходниках репозитория.

### Источники и устойчивость решений

- [Вектор воли](docs/WILL.md) учитывает подтверждённые и опровергнутые сообщения автора в соответствующей области. Возражения могут ослабить позицию до потери направления. Для разворота нужна самостоятельная альтернатива.
- Если позднее выяснилось, что несколько сообщений восходят к одному событию, Styx пересчитывает основания. Ранее выданные снимки сохраняются. Исправлено деление на ноль при подтверждении ранее полученного свидетельства.
- Внешнюю проверку можно [привязать к конкретному решению](docs/HTTP_API.md#проверка-конкретного-решения). Контекст памяти по умолчанию остаётся полным. Для экспериментов доступен [компактный формат](docs/MEMORY_STUDY.md).
- [Проверка на трёх моделях](docs/WILL_CALIBRATION.md) показывает ограничения расчёта. Вес сообщения остаётся эвристикой. [Калибровка достоверности](docs/WILL_ROADMAP.md) остаётся открытой задачей.
- Адаптер проверен с [Hermes Agent v1.1.3](https://github.com/NousResearch/hermes-agent/releases/tag/v1.1.3). Обновлён тег образа для тестового стека.

### Обновление

**При переходе с v1.0.33 требуется `styx migrate` до схемы `0019`.** Сохраните резервную копию, приостановите запись и [обновите daemon, worker и адаптер вместе](docs/DEPLOYMENT.md#will-sources). Конфигурацию моделей и сна можно сохранить.

## [v1.0.33] — 2027-01-02

В выпуск входят `styx-core 1.16.0`, `styx-hermes 1.11.5` и плагин OpenClaw `0.9.3` в исходниках репозитория.

### Как опыт влияет на направление

- [Вектор воли](docs/WILL.md) учитывает, чем заканчивались решения сохранить или пересмотреть позицию. При явном противоречии учитывается опыт в этой области. Между связанными областями возможен частичный перенос. Уверенность по-прежнему масштабирует длину шага.
- Собственный выбор, внешнее ограничение, пересказ, вывод и разовое исключение получают разные основания. После отзыва свидетельства Styx сохраняет историю прежнего решения и отмечает необходимость пересмотра. Открытый вопрос учитывается в потребности во сне.
- Все новые расчёты выполняются без дополнительных обращений к модели. Разметку связей выполняет штатный редуктор. [Синтетические проверки](docs/EXPERIENCE_TESTS.md) охватывают пять групп сценариев. [План продолжения](docs/WILL_ROADMAP.md) сохраняет оставшиеся девять.

### Обновление

[Обновите компоненты вместе](docs/DEPLOYMENT.md#will-inertia). При переходе с v1.0.32 схема БД остаётся `0018`, настройки сна и моделей сохраняются. Старые снимки остаются неизменными.

## [v1.0.32] — 2027-01-02

В выпуск входят `styx-core 1.15.0`, `styx-hermes 1.11.4` и плагин OpenClaw `0.9.2` в исходниках репозитория.

### Направление и длина вектора воли

- В [расчёте продолжения](docs/WILL.md) направление задаётся причинной историей. Уверенность масштабирует длину вектора при неизменном наборе подтверждённых следов. Метод работает без вызовов модели.
- Когда разные решения начинаются одинаково, Styx пробует показать фрагменты вокруг первого различия в прежнем бюджете. Если фрагменты по-прежнему совпадают, гипотеза скрывается. Для передачи гипотезы модели по-прежнему нужны полные тексты и место в контексте.

### Восстановление после отказов

- Изолированный отказ редукции перестаёт блокировать другие ветви только при подтверждённой независимости. При потере необходимого родителя или неопределённости защита сохраняется. [HTTP API](docs/HTTP_API.md) показывает причины и счётчики отдельно от факта доставки гипотезы в контекст.
- Команда `styx will-recovery` по умолчанию только читает данные. Подтверждение плана ставит в очередь одну редукцию. Исходный результат сохраняется для аудита. Повтор подтверждения не создаёт дубликат.

При переходе с v1.0.31 выполните `styx migrate` для схемы 0018 и обновите daemon и worker вместе. Старые снимки сохраняются. Миграция не запускает повторную обработку. [Порядок обновления и восстановления](docs/DEPLOYMENT.md#will-recovery).

## [v1.0.31] — 2027-01-01

В выпуск входят `styx-core 1.14.1`, `styx-hermes 1.11.3` и плагин OpenClaw `0.9.1` в исходниках репозитория.

### Непрерывность памяти после сна

- После консолидации и переосмысления Styx восстанавливает причинный порядок через замещённые записи. Предыдущие самостоятельные мысли остаются в контексте. Текст замещённых записей в него не возвращается.
- [Вектор воли](docs/WILL.md) и следующий ход опираются на одну последовательность событий. Если несколько сводок продолжают друг друга, агент возобновляет работу с последней. При забывании промежуточного события сохраняется связь между оставшимися шагами.
- При первом чтении Styx пересчитывает устаревшую проекцию памяти. Уже выданные снимки остаются неизменными.

### Проверки

- Добавлены [функциональные проверки и результаты эксперимента](docs/EXPERIENCE_TESTS.md) для выбора по накопленному опыту, калибровки прогнозов, ограничений действий и поздних подтверждений. Отдельно измеряется, какие факты дошли до модели и как она ими воспользовалась.

При переходе с v1.0.30 обновите daemon и worker вместе. Схема БД 0017, настройки моделей, расписание сна и версия плагина OpenClaw сохраняются. [Порядок обновления](docs/DEPLOYMENT.md).

## [v1.0.30] — 2027-01-01

В выпуск входят `styx-core 1.14.0`, `styx-hermes 1.11.2` и плагин OpenClaw `0.9.1` в исходниках репозитория.

### Вектор воли

- По причинной истории агента Styx вычисляет направление, силу и скорость изменения и экстраполирует две следующие точки. Для самого расчёта не нужны LLM и модель эмбеддингов.
- При развороте тенденции Styx может показать несколько вариантов. Если оснований недостаточно, оценка отсутствует. В контексте гипотеза занимает только свободное место и не становится новым свидетельством при редукции.
- Результат доступен через `GET /cognition/will` и в `will_projection.continuation` перед ходом. [Метод и пример](docs/WILL.md).

### Память и результаты действий

- При переосмыслении и консолидации Styx сохраняет связь с `@self`, когда новый след относится к агенту. Прежняя метка способности не переносится автоматически.
- В [памяти об объектах мира](docs/WORLD.md) учитывается история обязательств за пределами последних 32 сообщений. Перенос срока и исполнение связываются с конкретным обещанием. Первое место в общей выборке получает лучший результат смыслового поиска.
- Редуктор сохраняет начало и конец длинного сообщения. При нехватке места он оставляет последний результат или ошибку вместе с соответствующим вызовом и исходными номерами событий.

При переходе с v1.0.29 обновите daemon и worker вместе. Схема БД 0017, настройки моделей и расписание сна сохраняются. Ранее утраченные связи с `@self` автоматически не восстанавливаются. [Порядок обновления](docs/DEPLOYMENT.md).

## [v1.0.29] — 2027-01-01

В выпуск входят `styx-core 1.13.1`, `styx-hermes 1.11.1` и плагин OpenClaw `0.9.0` в исходниках репозитория.

### Оценка важности воспоминаний

- Hermes получает JSON Schema для оценки важности. Styx различает отсутствие `skip`, явный `null` и неверный тип. В диагностике виден этап проверки. Текст воспоминания и ответ модели в сообщение об ошибке не попадают.
- При `skip=true` с причиной оценка остаётся пустой. При `skip=false` Styx проверяет оценку и её обоснование. Если ответ неоднозначен, Styx сохраняет воспоминание без новой оценки.
- После основной консолидации Styx может один раз повторить оценку, отклонённую из-за формата. Лимит составляет один дополнительный запрос на агента за цикл сна. Исходная ошибка сохраняется. Ход и редукция повторно не запускаются.

При обновлении с v1.0.28 сохраняются схема БД 0017, расписание сна и назначения моделей. [Условия повтора и диагностика](docs/SLEEP.md#повтор-оценки-важности).

## [v1.0.28] — 2027-01-01

В выпуск входят `styx-core 1.13.0`, `styx-hermes 1.11.0` и плагин OpenClaw `0.9.0` в исходниках репозитория.

### Память об объектах мира

- Styx восстанавливает представление агента о человеке, другом агенте, организации, системе или о себе. Связи опираются на действующие воспоминания. Источник, время, уверенность и противоречия остаются различимыми.
- В следующей реплике можно продолжить тему местоимением, если объект определён однозначно в том же сеансе. Оператор может объединить объекты или разделить основания с записью в журнале.
- Перед компактизацией Hermes получает короткий срез. Следующий ход заново собирает актуальный контекст. Кэш модели и сжатие остаются под управлением Hermes.
- Для однократного импорта исходного профиля доступна команда `styx-hermes-import`. Она сохраняет исходные файлы и настройки.

Перед запуском обновлённых daemon и worker выполните `styx migrate` до схемы 0017. Расписание сна и назначения моделей сохраняются. [Порядок обновления и ограничения](docs/WORLD.md).

## [v1.0.27] — 2027-01-01

В выпуск входят `styx-core 1.12.0`, `styx-hermes 1.10.0` и плагин OpenClaw `0.9.0` в исходниках репозитория.

### Потребность во сне

- Агент видит накопленную нагрузку, её причины, динамику и результат последнего сна. Учитываются объём работы, эмоциональные переходы обоих знаков и прерванные циклы.
- Усталость временно влияет на выбор действий. Исходная эмоциональная история сохраняется, решение об отдыхе принимает агент.

### Продолжение работы

- Через `styx_request_sleep` агент оставляет следующий шаг и может начать консолидацию после текущего хода в любое время суток. После завершения адаптер передаёт событие в исходный сеанс Hermes или OpenClaw.
- Сообщение пользователя прерывает сон. Накопленная работа сохраняется. При остановке обработки агент получает событие сбоя. Плановый сон заканчивается по завершении работы, даже если окно ещё открыто.

### Обновление

Сохраните текущие `STYX_SLEEP`, назначения моделей и схему БД 0016. Обновите daemon, worker и используемые адаптеры. Для адресного пробуждения в Hermes нужны активный обработчик сообщений и разрешение профиля `plugins.entries.styx.allow_gateway_injection`. Если сон был выключен, он остаётся выключенным.

[Как работает сон и возобновление задачи](docs/SLEEP.md)

## [v1.0.26] — 2027-01-01

В выпуск входят `styx-core 1.11.0`, `styx-hermes 1.9.0` и плагин OpenClaw `0.8.3` в исходниках репозитория.

### Сон и память

- Включаемое расписание разделяет работу во время разговора, после паузы и в ночном окне. Редукция актов остаётся доступной во время разговора. Суточная консолидация, переосмысление и обслуживание связей выполняются ночью.
- Входящий ход будит своего агента. Невыполненная работа сохраняется до следующего окна вместе с границей обработанных данных. В контекст модели сведения о сне не добавляются.
- Hermes поддерживает общую модель памяти и семь отдельных назначений. Для работы без открытого чата добавлена команда `styx-hermes-executor`.

### Длинные запросы

- Исполнитель, который ответил дольше чем за пять секунд в пределах дедлайна, может сразу получить следующую часть диалога. Занятый исполнитель учитывается в `/readyz`.
- Styx сохраняет проверенные части диалога и пропускает уже обработанные участки пересекающихся заданий. В `/readyz` добавлен счётчик `queue.returned_pending`.

### Обновление

Обновите daemon и адаптер Hermes вместе. Схема PostgreSQL остаётся на `0016`. По умолчанию сохраняется прежнее расписание. [Инструкция по включению сна, выбору моделей и проверке очереди](https://github.com/colibri11/styx/blob/v1.0.26/docs/SLEEP.md).

## [v1.0.25] — 2027-01-01

В выпуск входят `styx-core 1.10.2`, `styx-hermes 1.8.7` и плагин OpenClaw `0.8.3` в исходниках репозитория.

### Совместимость

- Hermes v1.1.2. Адаптер учитывает окно модели и настройки профиля, чтобы
  Hermes передавал модели полную вставку памяти без замены на превью.
- OpenClaw 2026.12.23. Обновлены SDK, сведения о сборке и образы тестового
  стенда. Минимальная версия Gateway остаётся 2026.12.5.

### Исправлено

- Если модель вернула некорректный структурированный ответ при редукции, адаптер Hermes повторяет запрос один раз в пределах исходного таймаута.
- После окончательного сбоя родительского акта ядро прекращает повторные попытки обработки зависимого акта. Коды ошибок позволяют отличить этот случай от временного ожидания родителя.
- Тестовый стенд подключает собранный плагин OpenClaw без локального дерева зависимостей, чтобы избежать конфликта при регистрации.

### Обновление

С v1.0.24 обновите ядро и адаптер Hermes вместе. Для OpenClaw пересоберите расширение и подключите каталог с `dist/`, `skills/`, `package.json` и `openclaw.plugin.json`. [Инструкция по установке](https://github.com/colibri11/styx/blob/v1.0.25/extensions/styx/README.md).

Схема остаётся на 0016. При сохранении модели и бэкенда миграция БД и пересчёт эмбеддингов не требуются.

## [v1.0.24] — 2026-12-13

В выпуск входят `styx-core 1.10.1`, `styx-hermes 1.8.6` и плагин OpenClaw `0.8.2` в исходниках репозитория.

### Исправлено

- Если объединение воспоминаний создаёт цикл в корректном причинном графе, обработчик помечает заявку как `skipped`. Последующие проходы больше не пытаются применить тот же результат.
- При отказе исходные воспоминания, связи и результат модели сохраняются. Безопасные группы продолжают обрабатываться. Ошибки исходного графа и сбои PostgreSQL не приводят к окончательному пропуску заявки.

### Обновление

При переходе с v1.0.23 без смены модели и бэкенда миграция БД и пересчёт эмбеддингов не требуются. Схема остаётся на 0016. Ранее пропущенные заявки возвращать в очередь не нужно.

### Проверка

Прошли 95 тестов планирования, хранения причинного графа, редукции и консолидации. На PostgreSQL с pgvector проверены две одинаковые циклические заявки, сохранность графа и повторный проход. На 26 624 комбинациях графов и групп результаты совпали с независимой проверкой через graphlib.

## [v1.0.23] — 2026-12-13

В выпуск входят `styx-core 1.10.0`, `styx-hermes 1.8.5` и плагин OpenClaw `0.8.2` в исходниках репозитория.

**При переходе с Ollama на встроенную модель пересчитайте векторы до запуска агента**, даже если уже использовали `embeddinggemma:300m-qat-q8_0`. Порядок настройки, проверки и отката приведён в [инструкции перехода](https://github.com/colibri11/styx/blob/v1.0.23/docs/OLLAMA_TO_LOCAL.md). Схема PostgreSQL остаётся на 0016.

### Изменено

- Новые установки по умолчанию используют локальные эмбеддинги и генерацию через Hermes или OpenClaw. Для запуска daemon в режиме `host` настройте `STYX_HOST_MODEL_TOKENS`. Ollama и OpenAI-совместимые API остаются доступны.
- Встроенный движок llama.cpp устанавливается с `styx-core[local]`. По умолчанию используется EmbeddingGemma 300M QAT Q8_0 с 768 координатами. Можно выбрать другой совместимый GGUF.
- Команда `styx embedding-model` устанавливает веса из локального файла или реестра с проверкой SHA-256. Веса в дистрибутивы не входят.
- После настройки исходного профиля и локального профиля `inside` команда `styx embedding-migration offline --all-agents --target inside` пересчитывает память и фрагменты документов без агента, daemon и работающей Ollama. Прогресс сохраняется. Переключение выполняется отдельно для каждого агента после проверки полноты.

### Проверка

Пройдены 1548 проверок ядра, 176 тестов Hermes и контрактные проверки OpenClaw. На одноразовой PostgreSQL с pgvector проверены офлайн-переход и запуск daemon с недоступными адресами Ollama.

## [v1.0.22] — 2026-12-13

В выпуск входят `styx-core 1.9.0`, `styx-hermes 1.8.4` и плагин OpenClaw `0.8.2` в исходниках репозитория.

### Исправлено

- Забытые следы исключены из активного поиска. Результаты переосмысления и объединения доступны для поиска при наличии эмбеддинга.
- После замены или удаления узла зависимый акт использует сохранившиеся причинные связи. Параллельные ходы не наследуют соседнюю ветвь по порядку завершения.
- Hermes фиксирует родителя до первого запроса модели. OpenClaw учитывает родителя из журнала хоста и оставляет неоднозначные снимки свободными. В SDK 2026.12.10 на этапе `assemble` ещё нет ключа будущего хода, поэтому привязка по сессии остаётся предположительной.

### Добавлено

- Диагностика `root_text_status` показывает сокращение текста, совпадение разных фрагментов и нехватку места. Редуктор проверяет ссылки на воспоминания по снимку конкретного акта.
- Параметр `require_fresh=true` позволяет клиенту отложить ход и повторить запрос. Оба хоста по умолчанию продолжают работу при превышении 350 мс или недоступности ядра.
- Добавлены сравнение историй после переноса и эксперименты с сохранением решений. Альтернативное сжатие и правила социальных областей остаются исследовательскими. [Результаты волн 43–51](https://github.com/colibri11/styx/blob/v1.0.22/docs/IAM_V2_RESULTS.md).

### Обновление и проверка

При переходе с v1.0.21 миграция не требуется. Схема остаётся на `0016`. Обновите ядро и адаптеры согласованно. Перед откатом завершите очередь редукций новой версией.

Пройдены 404 проверки выбранного набора ядра на PostgreSQL с pgvector, 176 тестов Hermes и контрактные проверки OpenClaw. Проверены восемь сквозных сценариев с обоими хостами.

## [v1.0.21] — 2026-12-13

Состав: `styx-core 1.8.1`, `styx-hermes 1.8.3`, OpenClaw plugin `0.8.1`.
Релиз включает подготовленные изменения `v1.0.20`, описанные ниже.

### Исправлено

- Чтение `line_state.causal_frontier` и сохранённых `predecessor_frontier`
  допускает до 64 уникальных узлов графа вместо лимита четырёх остатков
  одного акта. Сохранённые узлы и связи не обрезаются.
- Миграция `0016_act_reduction_frontier.sql` согласует ограничение
  `cognitive_act_reductions` с границей графа. Лимит новых остатков одного
  акта остаётся равным четырём.
- Hermes-пакет закреплён за исправленным ядром `1.8.1`.

При обновлении выполните `styx migrate`. Миграция `0016` меняет только
ограничение таблицы; при переходе с `v1.0.19` также применяется `0015`.
Смена модели эмбеддингов запускается отдельно.

### Проверка

- 74 теста редукций, миграций и причинного графа прошли на изолированной
  PostgreSQL с pgvector. Проверены семь ветвей, чтение после commit,
  `no_residue`, повторное применение и слияние с сохранением всех связей.
- Проверено обновление схемы `0015 → 0016` без изменения сохранённых исходов,
  сохранение границы из 64 узлов и отклонение 65 предшественников/5 остатков.
- 174 теста Hermes-адаптера прошли на exact checkout Hermes `v1.0.3`.
  Wheel и sdist обоих Python-пакетов собраны; наличие миграции в ядре
  и зависимость адаптера от исправленного ядра проверены.

## [v1.0.20] — 2026-12-13

Подготовлен релиз совместимости с Hermes `v1.0.3` и OpenClaw `2026.12.10`.
Состав: `styx-core 1.8.0`, `styx-hermes 1.8.2`, OpenClaw plugin `0.8.1`.

### Совместимость

- Обновлены canonical host pins и точно закреплённый npm SDK/lock.
- Сохранены профильная изоляция и роль memory provider в Hermes;
  `MemoryProvider`, `MemoryManager` и транспорты проверены по exact tag.
- OpenClaw сохраняет durable `commitTurn`, rich-message passthrough и
  прежний минимум Gateway `2026.12.5`. Новый необязательный compaction
  `reason` не требует изменения поведения адаптера.
- Обновлены build provenance, версии адаптеров и deployment-инструкции.

### Inference и эмбеддинги

- Добавлены настройки inference backends, OpenAI-compatible inference и
  выполнение служебных model calls через host-плагины Hermes/OpenClaw.
- Добавлена возобновляемая фоновая миграция эмбеддингов между профилями:
  `styx embedding-migration start|status|pause|resume|cancel|activate`.
  Текущий поиск продолжает использовать активные векторы до явного переключения.
- Backfill учитывает foreground inference и приоритет свежих данных.
  Активация проверяет актуальность очереди и выполняет атомарное переключение
  при отсутствии активных runtime locks.
- Релиз включает миграцию БД `0015_embedding_migrations.sql`.
  При обновлении с `v1.0.19` выполните `styx migrate`; смена модели эмбеддингов
  запускается отдельно и не происходит автоматически.

### Проверка

- Hermes exact-source host-suite: 240 passed; контейнерный прогон с
  исходниками `v1.0.3`: 244 passed. Drift: 35/35.
- OpenClaw: TypeScript build, контрактные тесты, host-model/social-client
  на Node 24.22.1 и реальный `plugins inspect --runtime` npm `2026.12.10`:
  Styx активирован, `diagnostics: []`.

Upstream: [Hermes 1.0.3](https://github.com/NousResearch/hermes-agent/releases/tag/v1.0.3),
[OpenClaw 2026.12.10](https://github.com/openclaw/openclaw/releases/tag/v2026.12.10).

## [v1.0.19] — 2026-12-09

Исправление доставки памяти в Hermes 1.0. В релиз входят `styx-core 1.7.2`
и `styx-hermes 1.8.1`. OpenClaw plugin входит в релиз в версии `0.8.0`.

### Исправлено

- Адаптер передаёт ядру лимит вывода хука активного профиля Hermes, чтобы
  Hermes получил подготовленную вставку целиком.
- Ядро подбирает фрагменты по релевантности в пределах бюджета. При сокращении
  вставки оно сохраняет выданные наблюдения, а накопленный контекст передаёт
  целиком, если он помещается вместе с ними.
- Если размер ответа старого ядра превышает лимит, адаптер пишет предупреждение
  и оставляет наблюдения доступными для повторной доставки после истечения
  аренды. Если ядро уже учитывает лимит и даже минимальная вставка превышает
  его, оно откатывает аренду сразу.

Для полного бюджета Styx задайте в целевом профиле Hermes
`hooks.output_spill.max_chars: 16000`. Подробности в
[инструкции по выкладке](docs/DEPLOYMENT.md#лимит-вставки-памяти-styx).
Новых миграций БД в этом релизе нет.

## [v1.0.18] — 2026-12-08

Релиз совместимости: `styx-hermes 1.8.0` и OpenClaw plugin `0.8.0`;
`styx-core` остаётся `1.7.1`. Новых миграций БД нет.

### Совместимость

- Canonical host pins обновлены с Hermes `v2026.8.31` до `v1.0.0`
  и с OpenClaw `2026.8.2` до `2026.12.5`; npm SDK закреплён точно.
- Hermes adapter изолирует активные клиенты, snapshots, ancestry и
  дедупликацию по текущему профилю. Несколько сессий одного профиля могут
  сосуществовать; shutdown одной сохраняет остальные привязки.
- Credentials читаются через secret scope Hermes; orphan-профиль и
  unscoped multiplexed call не получают память или credentials другого
  профиля. `styx.json` читается из текущего profile home.
- Dockerfile получает закреплённый uv из package manager Hermes 1.0.
- OpenClaw bootstrap сохраняет explicit load path и managed link install
  record: provenance и capability acceptance переживают повторный старт.
- OpenClaw plugin требует Node `>=24.16.0 <25 || >=26.1.0` и SDK/Gateway
  `>=2026.12.5`. Durable `commitTurn` и прежняя роль context engine сохранены.
- Styx в Hermes остаётся memory provider; cache lifecycle и compaction
  управляются Hermes. После замены/отключения transport plugin нужен restart.

Upstream changes: [Hermes 1.0.0](https://github.com/NousResearch/hermes-agent/releases/tag/v1.0.0),
[OpenClaw 2026.12.5](https://github.com/openclaw/openclaw/releases/tag/v2026.12.5).

## [styx-core 1.7.1] — 2026-09-03

Подготовлено, но не опубликовано: строгий structured-output контракт для
редукции завершённых когнитивных актов.

### Исправлено

- Act-residue reducer передаёт Ollama динамическую JSON Schema, ограниченную
  координатами конкретного акта. Недоступные channel/action/observation
  ссылки нельзя сгенерировать как формально допустимый результат.
- Аффективные и неаффективные residues разведены непересекающимися ветками:
  `affect` обязателен только для `affective_coordinate`, включая запрет
  `affect: null` у остальных ролей; сохраняется не более одной аффективной
  координаты.
- Повторные одинаковые evidence refs сворачиваются детерминированно с
  сохранением первого вхождения: Ollama не гарантирует исполнение schema
  keyword `uniqueItems`, а дубликат не является новым свидетельством.
- Краткий `no_residue.reason` ограничен при генерации 240 символами. Защитный
  приём результатов от legacy/mock clients допускает до 2048 символов и
  детерминированно усекает превышение вместо terminal failure.
- Общий Ollama client сохранил `format: "json"` по умолчанию и получил
  opt-in schema-object для callers, которым нужен constrained decoding.

### Проверка

- Исходный production fixture воспроизводит contract failure без схемы и
  проходит через schema-object и существующий поствалидатор со схемой.
- Fresh Docker core на PostgreSQL + Ollama: **1858 passed / 16 expected
  skipped / 0 failed**; Hermes compatibility: **236 passed / 0 failed**.

## [styx-core 1.7.0 / styx-hermes 1.7.0 / OpenClaw 0.7.0] — 2026-09-03

Опубликовано в репозиторном релизе
[`v1.0.16`](https://github.com/colibri11/styx/releases/tag/v1.0.16):
изолированный контур scoped social evidence с явными участниками, областями,
свидетельствами и разрешениями.

### Добавлено

- Additive migration `0014_social_attestations.sql`: agent-scoped ledgers
  actors, scopes, encounters, attestations, pair projections, visibility
  grants и delivery receipts.
- Отдельный hash-only registry социальных principals с grant'ами на agent и
  capability; отсутствие registry полностью закрывает social API.
- Явные операции encounter, signed attestation, revision, dissolution,
  exact-target grant/revocation, projection/explain и delivery;
  Hermes/OpenClaw получают отдельный credential только для этого route family.

### Изменено

- Взаимность вычисляется локально внутри одного scope/protocol из двух
  подтверждённых act'ов разных principals. Одностороннее свидетельство, self-report,
  чужой report, текстовая фраза или generic knowledge-graph relation не
  создают взаимность.
- Получатель видит разрешённое social evidence только после отдельного
  visibility grant и durable delivery receipt — как обычное preliminary
  observation. Оно не внедряется напрямую в carrier или model prompt.

### Надёжность и безопасность

- Нет глобальных флагов consciousness/personality, общего каталога actors или
  автоматического attestation по classifier/model output.
- Registry хранит только SHA-256 токенов; обычный daemon bearer не заменяет
  social principal. Для cross-principal transfer agent/capability grant не
  заменяет scope/evidence grant, а закрытые координаты не перечисляются через
  ошибки.
- Verified act требует HMAC exact-body подпись; private validation input не
  отражается в HTTP error/log. Обычный `/analytics` не раскрывает social
  counts, а delegated grant-check выполняется атомарно с операцией.
- Revision/revocation/dissolution сохраняют append-only историю; projection
  versioned и ограничена своей scope/policy.

### Проверка текущего checkpoint

- Targeted pure/auth/storage/HTTP gates, real PostgreSQL concurrency и
  end-to-end visibility/delivery прошли без ошибок.
- Fresh Docker core на real PostgreSQL + Ollama: **1853 passed / 16 expected
  skipped / 0 failed**; полный Hermes: **236 passed / 0 failed**. OpenClaw
  build/contract suite green; host runtime: **5 passed / 3 expected skipped**.
- Cross-cutting deterministic audit Waves 38–42 закрыт. Опциональный
  последовательный SGLang probe достиг `/v1/*`, но bounded response завершился
  невалидным JSON (`schema_invalid`); deterministic gate не затронут.
- Опубликованы commit `0795ece`, tag `v1.0.16` и GitHub Release.

## [Prepared checkpoint — styx-core 1.6.0 / styx-hermes 1.6.0 / OpenClaw 0.6.0]

Подготовлено, но не опубликовано: host-owned event-driven continuity и
model-independent execution provenance. Версии не означают наличие tag/release.

### Добавлено

- Migration `0013_ready_events_model_provenance.sql`: durable content-free
  readiness generations, claim leases/redelivery и typed act provenance v1.
- Authenticated claim/resolve/signal API и явные Hermes/OpenClaw client
  primitives без фонового model loop внутри Styx.
- Family-level readiness/provenance analytics и content-free act provenance в
  causal lineage explain.

### Изменено

- Новый external observation атомарно создаёт одну readiness generation;
  exact retry, preturn, commit, reducer и carrier rebuild не создают wakeup.
- Terminal commit фиксирует actual provider/runtime/model adapter coordinates;
  legacy `model/platform` нормализуются в тот же schema v1.
- Provider/model provenance входит в strict commit fingerprint, но не входит в
  causal root, carrier identity, observation order или memory eligibility.

### Надёжность и безопасность

- Claim — at-least-once: один active lease на event, expiry даёт redelivery,
  `presented` требует exact snapshot/observation coverage, discard требует
  controlled policy reason и не удаляет evidence.
- Provenance rejects URLs/IP/credential-shaped identifiers, unknown keys,
  неверные hashes и неподдерживаемые families. Endpoint хранится как alias.
- Ollama и SGLang имеют разные runtime/protocol values; core не вызывает ни
  модель, ни host wakeup по ready-event.

### Проверка текущего checkpoint

- Targeted PostgreSQL/HTTP/provenance gate: **54 passed**; migration/storage
  gate: **18 passed**; Hermes/core pure boundary: **67 passed**.
- Fresh Docker core на real PostgreSQL + Ollama `.32`: **1826 passed / 16
  expected skipped / 0 failed**; полный Hermes: **232 passed / 0 failed**.
  OpenClaw build/contract suite green; host runtime: **5 passed / 3 expected
  skipped**.
- Push/tag/release не выполнялись.

## [Prepared checkpoint — styx-core 1.5.0 / styx-hermes 1.5.0 / OpenClaw 0.5.0]

Подготовлено, но не опубликовано: versioned causal reduction, forgetting и
nearest-retained rewiring. Версии не означают наличие tag или release.

### Добавлено

- Additive migration `0012_causal_rewiring.sql`: content-addressed immutable
  causal nodes, durable operation ledger, versioned validated edge ledger и
  content-free tombstones.
- Детерминированный graph planner и единый transactional apply для canonical
  consolidation, reinterpretation и forgetting с exact source/root/version
  fences.
- Opt-in conservative forgetting scheduler, content-free lineage explain и
  causal graph counters в per-agent analytics.

### Изменено

- Whole-line carrier v2 строится из полного current active node+edge snapshot.
  Legacy/quarantined history остаётся диагностической; applied transforms
  становятся model-visible без дублирования superseded source text.
- Canonical consolidation/reinterpretation создают новый node и закрывают
  старые edges/status в одной операции; legacy writers остаются только для
  legacy rows.
- Upgrade с Wave 38 пересчитывает root/frontier SQL-эквивалентом pure
  алгоритма и инвалидирует carrier-v1 cache.

### Надёжность и безопасность

- Self/cross-agent/duplicate edges, cycle, stale CAS и changed idempotency
  request отвергаются. Повреждённый edge snapshot закрывает carrier целиком.
- Tombstone обязан предшествовать forgetting; physical delete active
  canonical node запрещён. Active emotional cause lease защищает связанный
  residue, отсутствие embedding не трактуется как низкая релевантность.
- Counterfactual fixtures подтверждают сохранение downstream choice при
  полностью удержанном successor-вкладе и изменение choice при исчезновении
  уникального не удержанного вклада; UUID/time/embedding остаются sham.

### Проверка текущего checkpoint

- Host core release gate: **1769 passed / 48 expected skipped / 0 failed**.
- Fresh Docker core на real PostgreSQL + Ollama `.32`: **1813 passed / 16
  expected skipped / 0 failed**; styx-hermes: **231 passed / 0 failed**.
- OpenClaw contract suite green; provider-neutral host integration:
  **5 passed / 3 expected skipped**. Hermes canonical preturn smoke green.
- Первый широкий host-run исчерпал Docker disk на PostgreSQL WAL; удалён
  только rebuildable build cache, named volumes сохранены, recovery завершён.
  Повторные чистые host/Docker gates выше прошли без infra errors.
- Push/tag/release не выполнялись.

## [Prepared checkpoint — styx-core 1.4.0 / styx-hermes 1.4.0 / OpenClaw 0.5.0]

Подготовлено, но не опубликовано: durable perception/action feedback. Версии
не означают наличие tag или release.

### Добавлено

- Additive migration `0011_durable_observations.sql` и authenticated
  `POST /cognition/observations` для коротких, предварительно редуцированных
  внешних различий с source idempotency, stream sequence, reducer provenance
  и optional agent-scoped action correlation.
- Exact immutable presentation payload/hash/version, recoverable lease,
  terminal consumption и frozen observation evidence общего act reducer-а.
- Явные `cognition_observe`/`cognitionObserve` clients в Hermes/OpenClaw,
  per-agent backpressure и bounded queue counts/age/status observability.

### Изменено

- Active prompt содержит canonical `observations` ровно один раз; deprecated
  `pending_consequences` остаётся только response mirror на mixed-version
  цикл. Commit возвращает canonical `consumed_observations` и прежний alias.
- Same-act tool result/error по-прежнему остаётся journal evidence и не
  публикуется host adapter-ом как post-act observation автоматически.
- Observation не меняет subjective line при ingest, presentation или
  consumption. Только validated residue последующего terminal act может
  изменить causal root/carrier; `no_residue` сохраняет line version.

### Надёжность и безопасность

- Exact retry создаёт одну row, изменённый payload/sequence collision получает
  `409`; overflow получает `429`/`Retry-After` без удаления pending rows.
- Observation-before-act поздно разрешается по точным action coordinates.
  Cross-agent reference и несовпадающий ordinal/event не становятся resolved;
  correlation не трактуется как доказанная причинность.
- Frozen source/presentation payload защищён constraints/triggers и повторно
  валидируется перед reducer. Omitted/unpresented row не consume'ится и не
  становится reducer evidence.

### Проверка текущего checkpoint

- Wave 39 PostgreSQL/HTTP/reducer gate: **133 passed** на host и в fresh
  Docker image; pure config/model/Hermes-client boundary: **35 passed**;
  полный Docker Hermes: **231 passed**.
- OpenClaw npm contract suite: green; provider-neutral Docker/host integration:
  **5 passed / 3 expected skipped**; runtime loaded/activated plugin 0.5.0 на
  OpenClaw 2026.8.2, plugin diagnostics пусты.
- Полный host DB-suite без внешнего embedding runtime достиг
  **1691 passed / 54 skipped**; оставшиеся **35 failures** относятся к
  недоступному в этом контуре Ollama. После отдельного разрешения полный fresh
  Docker core-suite на real PostgreSQL + Ollama завершён: **1779 passed / 16
  skipped / 0 failed**. Первый запуск с живым daemon дал только 27 setup
  deadlocks на fixture DDL; после штатной остановки daemon повторный suite
  прошёл без ошибок и без дополнительных правок кода.
- Push/tag/release не выполнялись.

## [Prepared checkpoint — styx-core 1.3.0 / styx-hermes 1.3.0 / OpenClaw 0.4.0]

Подготовлено, но не опубликовано: durable act residue и causal carrier всей
валидированной сохраняющейся линии. Эти версии не означают наличие tag или
release. Полный Docker closure gate пройден на реальных PostgreSQL и Ollama.

### Добавлено

- Additive migration `0010_act_residue_carrier.sql`: versioned outcome ledger
  каждого terminal cognitive act, reducer provenance/evidence, causal
  root/frontier и exact carrier coverage/status.
- Canonical asynchronous reducer с bounded frozen input snapshot и исходом
  `0..4` evidence-bound residues. Применение идемпотентно и атомарно; штатный
  `no_residue` не создаёт ложную память.
- Query-independent whole-line carrier с честными состояниями
  `empty|provisional|ready|stale|degraded` и отдельным freshness fence
  непосредственного predecessor.

### Изменено

- Tool result/error, уже увиденный внутри act, остаётся ordered same-act
  evidence и не переиздаётся как future-world consequence. Explicit future
  evidence остаётся отдельным lease/ack каналом до observation contract
  следующей волны.
- Affective coordinate выводится тем же canonical reducer-ом и входит в тот же
  act lineage; отдельный post-commit affect observer сохранён только как
  mixed-version legacy fallback.
- Active carrier/reconstruction принимают только provenance
  `validated_act_residue`. Legacy/unknown и ещё не поддержанные transform rows
  сохраняются для audit/coverage, но не влияют на model-visible semantics.
- Повтор `/cognition/commit` сравнивает hash bounded caller request:
  идентичный retry остаётся duplicate, изменённый payload под тем же host key
  получает `409`.

### Надёжность и безопасность

- Parent reduction применяется до child: порядок worker execution не может
  инвертировать ancestry. Crash/orphan задачи восстанавливаются bounded retry
  sweeper-ом и после исчерпания budget переходят в `terminal_failure`.
- Timestamp, UUID, embedding, quarantine и техническая метаинформация не
  меняют активную семантику carrier; невозможность вместить все roots закрывает
  carrier целиком вместо выдачи частичного prefix.
- Queue/result/error surfaces хранят безопасные координаты и коды вместо raw
  dialogue; старые gatekeeper/consolidation/reinterpret writers ограждены от
  мутации validated residues до полноценного causal rewiring.

### Совместимость и миграция

- Core и оба host adapter-а обновляются согласованно после migrations
  `0009` и `0010`. Binary-only rollback на writer без reducer provenance и
  outcome ledger не поддерживается.
- Новые operational настройки: `STYX_COGNITION_REDUCTION_WAIT_S`,
  `STYX_ACT_RESIDUE_RETRY_TICK_S`, `STYX_ACT_RESIDUE_MAX_ATTEMPTS`.

### Гейты на текущем checkpoint

- PostgreSQL targeted: **271 passed**; pure targeted: **80 passed**.
- Docker build: green; isolated Docker core targeted: **277 passed**;
  Hermes cognition hooks: **32 passed**.
- OpenClaw `npm test`: green; Docker provider-neutral integration:
  **5 passed / 3 expected skipped**; runtime inspect: plugin loaded/activated,
  package 0.4.0 на OpenClaw 2026.8.2.
- Focused final review: **ACCEPT**.
- Полный external-model Docker core: **1762 passed / 16 skipped / 0 failed**
  на real PostgreSQL + Ollama; четыре model-dependent skip соответствуют
  контрактному `skip`/fail-open ответу модели, остальные — явные host-only и
  provider-neutral ветки. Полный Docker Hermes: **230 passed / 0 failed**.
- Wave 38 closure gates пройдены; tag/release не создавались.

## [Prepared checkpoint — styx-core 1.2.0 / styx-hermes 1.2.0 / OpenClaw 0.3.0]

Подготовлено, но не опубликовано: IAm v2 cognitive continuity. Указанные
версии пакетов не означают наличие tag или release.

Это промежуточный Wave 37 checkpoint. Текущий контракт 1.3.0 выше отменяет
автоматическое переиздание same-act tool result/error как consequence и
переносит affective reduction в общий canonical reducer.

### Добавлено

- Миграция `0009_cognitive_continuity.sql`: явные memory domains и
  `line_eligible`, cognitive act/action/consequence journals, fenced snapshots,
  typed memory lineage и versioned technical will projection всей live
  subjective line.
- Atomic `POST /cognition/preturn` и `POST /cognition/commit`: единый
  pre-generation envelope, snapshot acknowledgement, durable `host_key`
  idempotency, declared parentage, ordered bounded/redacted tool events и
  action→consequence feedback.
- Consequence transport сохраняет до 32 явно переданных consequences и
  создаёт consequence для каждого допустимого `result`/`error` tool event;
  общий валидируемый bound — 96, без тихого отбрасывания хвоста.

### Изменено

- Raw dialogue, documents и experience intake больше не входят в subjective
  recall/will только по факту хранения. Reconstruction использует лишь live
  `subjective_trace` с `line_eligible=true`; archive/dialogue остаются
  отдельными cited-evidence каналами.
- Hermes и OpenClaw используют одинаковый preturn/terminal contract. OpenClaw
  v2026.8.2 продвигает только принятый transcript turn через restart-safe
  `ContextEngine.commitTurn` outbox; affect является координатой завершённого
  act и не смешивается с will projection.
- OpenClaw `assemble` сохраняет исходные AgentMessage без потери tool/multimodal
  metadata, объединяет штатный memory prompt с одним Styx envelope и связывает
  unkeyed fallback snapshots с accepted advancement только внутри session.
- Публичная терминология выровнена с текущими `IAmBook.md` и
  `IAmPhilosophyOfSilicon.md`: Styx описывается как одна Locus-style рабочая
  архитектура, без утверждения о личности, сознательности или месте `я`;
  конкретные reducers/tiers/blends остаются инженерными политиками.

### Совместимость и миграция

- Обновление core и host adapters выполняется согласованно с применением
  migration `0009`. Legacy cognition surfaces остаются additive-совместимыми.
- Mixed-version fallback разрешён только при `404` нового cognition endpoint;
  timeout, auth, validation и server errors не запускают legacy double-write.
- OpenClaw plugin требует `>=2026.8.2`; hook-based finality предыдущей линии
  заменена declared transcript semantics и atomic idempotent `commitTurn`.
- Схема additive, но старый writer не задаёт новые domain guards: binary-only
  rollback без согласованного восстановления/обратной миграции БД не
  поддерживается.

## [styx-core 1.1.0 / styx-hermes 1.1.0] — 2026-09-01

Причинно непрерывное affect-состояние вместо эмоциональной style-инструкции.
OpenClaw plugin обновлён до `0.2.0`.

### Добавлено

- Миграция `0008_emotional_evidence.sql`: immutable `emotional_events`,
  append-only lifecycle причин с same-agent FK и lease, lineage переходов,
  aggregate/transition confidence и provenance снимков memories/baseline.
- Idempotent `POST /affect/observe_turn` и расширенный `GET /agent_state`.
- Hermes `post_llm_call` и OpenClaw terminal `agent_end`: bounded завершённый
  user/assistant/tool turn наблюдается до diary ingest. Следующий OpenClaw
  pre-prompt ограниченно ждёт pending terminal transition.
- Recall возвращает bounded structured affect evidence памяти; free-form
  причина, posture и style-команды туда не входят.

### Изменено

- Stimulus собеседника отделён от reaction агента. Состояние меняется только
  из наблюдаемого завершённого когнитивного акта; batch peer VAD сохраняется
  как evidence и не назначается агенту напрямую.
- `<styx-self-state>` теперь содержит controlled cause classes/coordinates и
  взвешенную cognitive policy внимания, проверки, ветвления, неоднозначности
  и завершения. Названия эмоций, `Тебе сейчас X` и причинная проза удалены из
  активного prompt.
- Reaffirmation продлевает выбранную evidence-причину без повторной delta;
  revision меняет силу и cognitive posture продолжающейся причины через
  `new_support - old_support`; controlled `cause_subject` различает причины
  одного класса без свободной прозы. Resolution/supersession/expiry
  оформляются append-only и прекращают
  support. Decay делит интервал по моменту lease expiry.
- `emotional_state.confidence` означает достоверность всей проекции;
  `transition_confidence` — только нового наблюдения. Unknown mass
  консервативно снижает aggregate confidence.
- Baseline считается по времени, сериализован per agent, монотонен при
  нескольких workers и учитывает интервалы неизвестной уверенности.
- Batch-derived memory (short и routed tail) наследует affect исходного окна,
  а не состояние worker во время выполнения.

### Исправлено

- OpenClaw больше не считает промежуточный `afterTurn` tool-loop завершённым
  актом. Same-run callbacks single-flight; serialized per-scope tail сохраняет
  порядок поздних commits после prompt timeout; affect выполняется до bounded
  attachment phase под общим deadline. Durable dialogue idempotency
  сохраняется после restart через PostgreSQL partial UNIQUE key.
- Hermes передаёт physical-turn idempotency key и в `/affect/observe_turn`, и
  в `/sync_turn`; повтор с changed content/split остаётся одной diary-парой.
- Gatekeeper MERGE переносит affective provenance вместе с победившим
  содержимым и инвалидирует stale hot-entry; batch evidence датируется
  исходным окном, а reducer хранит все active и только bounded inactive tail.
- Shared psycopg reads self-state/agent-state используют тот же mutex и
  завершают read transaction до release; observer не держит transaction во
  время model call.
- Hermes affect timeout увеличен до 20 s: больше core observer deadline 8 s
  и меньше host hook deadline 30 s. Source/tool preprocessing ограничивается
  до обхода больших структур.
- Free-form audit cause проходит deterministic secret/PII redaction и никогда
  не возвращается в доверенный model context.

### Совместимость и откат

- `styx-core` и `styx-hermes` 1.1.0 обновляются совместно. Миграция additive;
  legacy rows сохраняют NULL provenance.
- `STYX_AFFECTIVE_TRANSITION_ENABLED=0` отключает causal observer и позволяет
  временно вернуть legacy peer-only sentiment path.
- OpenClaw требует `>=2026.5.3` и
  `plugins.entries.styx.hooks.allowConversationAccess=true`.

### Гейты

- Объединённый affect/storage/memory/API набор в Docker PostgreSQL:
  **287 passed / 0 failed** на пересобранном current-workspace image.
- Docker full `styx-hermes`: **219 passed / 0 failed** на пересобранном image;
  host checkout: **213 passed / 6 container-only skipped**.
- OpenClaw `npm test`: TypeScript build, version/SDK и terminal-hook contract —
  green.
- Full core на пересобранном current-workspace image:
  **1529 passed / 10 skipped**; оставшиеся 52 LLM/embedding теста не прошли
  из-за недоступного из контейнера Ollama. Все целевые affect/storage/API
  проверки прошли отдельно; cleanup deadlock в повторном прогоне не возник.
- Current external SGLang revision-case не запустился: endpoint не принимал
  соединение. Strict schema/revision semantics покрыты deterministic tests;
  этот infra-gate не замаскирован как успешный.

## [styx-hermes 1.0.12] — 2026-09-01

Compat-доводка под **Hermes Agent v0.21.0 (тег `v2026.8.31`)**. `styx-core`
без изменений (1.0.10).

### Исправлено

- **Prompt-cache transport contract Hermes 0.21.** Styx больше не перетирает
  физический Codex `session_id` идентификатором агента и не добавляет сырой
  `prompt_cache_key` на chat-completions endpoints без заявленной поддержки.
  `agent_id` передаётся upstream как rotation-stable `cache_scope_id`; Hermes
  сам строит content-addressed key, ограничивает его до wire-лимита и выбирает
  правильное расположение для OpenAI/Codex/xAI/GitHub. Явные per-call и
  per-agent overrides сохраняют прежний приоритет через штатный
  `request_overrides`; конфликтующие native top/nested формы нормализуются в
  одно provider-native wire-поле с порядком
  `per-call → native top → native nested → per-agent`.
- **Pre-compress memory handoff.** Зафиксирован закрытый upstream-gap:
  `on_pre_compress()` теперь реально доходит до `memory_context` штатного
  compressor. Styx намеренно остаётся на legacy checkpoint API v1 — recall
  существующей памяти не выдаётся за durable checkpoint отбрасываемого
  transcript.

### Изменено

- Docker pin обновлён на официальный s6-образ
  `nousresearch/hermes-agent:v2026.8.31`; документация учитывает новый путь
  `entrypoint-dispatch.sh → /init → main-wrapper.sh`. Compose не включает
  внешний `init`, поэтому supervisor-path сохраняется.
- Штатный teardown test-stack теперь документирован как `down` без `-v`;
  named volume'ы не удаляются неявно.
- Переякорены upstream-контракты plugin discovery, memory manager,
  compression, prompt caching и transports. Динамический unload general
  plugin в уже живом процессе по-прежнему требует restart: публичного
  `ctx.register_transport` в Hermes нет, поэтому transport registry не входит
  в новый lifecycle ledger PluginManager.

### Гейты

- Host `styx-hermes`: **198 passed / 7 skipped** против точного checkout
  `v2026.8.31` (`29112bef…`).
- Отдельные transport + MemoryManager compat regression tests: **70 passed**.
- Docker build официального amd64 base digest `sha256:87af7c6…`:
  `styx-hermes==1.0.12` установлен в Hermes venv.
- Docker in-container full `styx-hermes`: **205 passed / 0 failed** с реальным
  PostgreSQL; dispatcher запускает s6 как PID 1, attach сохраняет
  `context.engine: compressor`.

## [styx-hermes 1.0.11] — 2026-07-18

Compat-валидация под **Hermes Agent v0.18.2 (тег `v2026.7.7.2`)** (ADR § 65).
`styx-core` без изменений (1.0.10). Патч-бамп Hermes 0.18.0→0.18.2 (v0.18.1 —
infra-patch, ~667 коммитов почти целиком installer/dashboard/WhatsApp/MCP;
v0.18.2 — WhatsApp Baileys dep fix).

### Изменено

- **ABI-breaks на наших поверхностях НЕ найдены** — код адаптера не менялся
  (4 аналитика ∥ по поверхностям, скоуп § 56: Styx = memory-provider):
  - `MemoryProvider` ABC (`agent/memory_provider.py`) — **байт-в-байт не менялся**
    между v0.18.0 и v0.18.2. `StyxMemoryProvider` инстанцируется без правок.
  - `agent/transports/{codex,base,anthropic}.py` — не менялись; `super().build_kwargs`
    обоих Styx-транспортов цел. `chat_completions.py` (+11) — только тела метода
    (reasoning effort из `reasoning_config`, Poolside int `finish_reason`→str),
    сигнатуры целы.
  - Plugin lifecycle (`hermes_cli/plugins.py` +214) — exclusive-эвристика,
    `hermes_plugins.<slug>` namespace, `invoke_hook`/`pre_llm_call` живы; двойной
    shim не задет (`styx-memory` защищён явным `kind: exclusive` + маркером).
  - `memory_manager.py` (+7) — off-path `sync_turn` executor переведён на
    `DaemonThreadPoolExecutor` (нейтрально); § 54 routing-порядок цел.
  - `prompt_caching.py` (+48) — контракт cache-control цел; native-anthropic
    путь Styx идентичен.
- Переякорены координаты в `hermes-anchors.md` (0.18.0→0.18.2, drift 0) +
  4 семантические заметки (DaemonThreadPoolExecutor / model-provider ветка
  эвристики / `_can_carry_marker` / chat_completions тела). Поправлен
  drift-checker blindspot на `prompt_caching.py:49-79`→`:84-119`. Обновлён
  устаревший комментарий координат agent_init в `providers/memory.py`.
- Дефолт `HERMES_IMAGE` → `v2026.7.7.2` (compose + Dockerfile). Пин
  `styx-core==1.0.10` без изменений.

### Гейты

Drift-sentinel **56/56** (0 drift); host styx-hermes (числа впишет ТЛ после
прогона); Docker in-container hermes; live e2e на официальном образе
`nousresearch/hermes-agent:v2026.7.7.2`. Методология agent-team (4 аналитика ∥
→ адъюдикация ТЛ → 2 фиксера ∥ → гейты).

## [styx-hermes 1.0.10] — 2026-07-02

Compat-валидация под **Hermes Agent v0.18.0 (тег `v2026.7.1`)** (ADR § 64).
`styx-core` без изменений (1.0.10).

### Изменено

- **ABI-breaks на наших поверхностях НЕ найдены** — код адаптера функционально
  не менялся (выверено по всем зависимым surface'ам). Diff 0.17.0→0.18.0
  крупный (мажорный релиз), но memory-provider контракт цел:
  - `MemoryProvider` ABC — новый **не-абстрактный** `backup_paths() -> list[str]`
    (default `[]`, Styx не реализует — состояние в PG); абстрактный набор
    (`name`/`is_available`/`initialize`/`get_tool_schemas`) не изменился →
    `StyxMemoryProvider` инстанцируется без правок.
  - Plugin lifecycle (kind=exclusive по маркеру, `get_tool_schemas` статичен
    до init — § 54, `styx_*` тулы on-by-default) — живы; аддитивные фичи
    (override-гейт `register_tool`, `normalize_tool_schema`,
    `notify_memory_tool_write`) Styx-нейтральны.
  - Transport ABC / codex / chat_completions — без новых abstract; гейт
    `not is_github and not is_xai` жив. Hermes-default сменил дефолтный
    `prompt_cache_key` с `session_id` на content-addressed `pck_<hash>`
    (фикс cron-cache-cold) — `StyxCodexTransport` перетирает своим agent-scope
    ключом, не задет.
  - prefetch (§ 56, непрерывность памяти) жив: `turn_context` → `memory_manager`
    → `provider.prefetch`, инъекция в `conversation_loop`.
- **Обновлён 1 тест** — `test_codex_transport.py` пинил старый Hermes-default
  cache_key (`session_id`); переписан на проверку **контракта passthrough**
  (сверка с выводом `ResponsesApiTransport`, а не с конкретным значением) —
  устойчив к будущим сменам дефолта Hermes.
- Переякорены ~40 координат в `hermes-anchors.md` (0.17.0→0.18.0, drift 0) +
  3 семантические заметки (`backup_paths` / content-addressed cache_key /
  compression-lock в compress-пути).
- Протухший пин `styx-core==1.0.8` → `==1.0.10`. Дефолт `HERMES_IMAGE` →
  `v2026.7.1` (compose + Dockerfile).

### Гейты

Drift-sentinel **56/56** (0 drift; счётчик 57→56 при переякоривании); host
styx-hermes **172 passed / 6 skip**; Docker in-container hermes **178 passed /
0 fail**; live e2e на официальном образе `nousresearch/hermes-agent:v2026.7.1`
(локальная Ollama `coding-model` — GLM 429 избегнут): Hermes 0.18.0 boot,
`StyxMemoryProvider` инстанцируется, attach идемпотентен (`context.engine:
compressor` — Styx = memory-provider, § 56), `sync_turn 200`, memories 0→2,
`styx_search_archive` вызван → `POST /search_archive 200` (§ 54 жив), корректный
recall на 2-м ходу. Методология agent-team (4 аналитика ∥ → адъюдикация ТЛ →
2 фиксера ∥ → гейты). Новый worktree `~/OpenCode/hermes-agent-v2026.7.1`.

## [styx-core 1.0.10] — 2026-07-01

Defect-fix по отзыву девопса (ADR § 63): `usage_classification` валил весь
батч терминально при неполном/неидеальном ответе локальной модели.
Отдельный участок от триады § 62 (найден на проде **после** её деплоя),
родственный § 62.2 (устойчивость к неидеальному выводу qwen3:4b-local).
`styx-hermes` без изменений (1.0.9).

### Исправлено

- **usage_classification: строгая реконсиляция валила весь батч на
  неполном ответе модели → задачи залипали в `failed`.** Блок «Reconcile»
  требовал «каждый входной memory_id ровно один раз, ничего лишнего» и
  бросал `OllamaTerminalError` на любом отклонении: `unknown` (id вне
  входного набора), `duplicate`, `missing` (модель пропустила элемент).
  qwen3:4b-local на части контента детерминированно пропускает элемент →
  перезапуск не помогал. Реконсиляция сделана **терпимой**: применяются
  валидные классификации (`unknown` игнорируется — не в живом наборе,
  корректность; `duplicate` — first-seen wins); пропущенные `memory_id`
  остаются `used_in_output=false` до естественной переклассификации на
  будущем recall-событии. `log.info` при неполноте (не terminal), задача
  завершается `done` с observability-полями (`unknown_memory_ids`,
  `duplicate_memory_ids`, `unclassified_memory_ids`). Границы:
  `schema_mismatch`/`bad_payload` остаются терминальными; классификация к
  `memory_id` вне живого набора не применяется. Реконсиляция теперь
  расходится с memorybox-портом (был strict-terminal) — задокументировано
  в докстринге модуля.

### Гейты

Drift-sentinel 57/57 (0 drift); host styx-core 1295 passed / 0 failed
(реальные PG+Ollama); точечный тест usage_classification 20 passed под
`-W error::DeprecationWarning` (0 warning); Docker in-container —
real-Ollama `test_classifier_real_qwen3_flips_used_in_output` PASSED +
все 20 usage-тестов на реальном PG (non-DB core 901/0-fail; полная
~1500-батарея зависла на неотносящемся docker-exec integration-тесте
изнутри контейнера — инфра, прогнан fix-релевантный сигнал напрямую).
Методология agent-team (1 dev → 2 ревьюера → адъюдикация ТЛ → свежий
фиксер → гейты).

### Развёртывание

Редеплой styx-daemon + рестарт залипших `usage_classification` задач
(`status=failed→pending`, `retry_count=0`, `error LIKE
'%classification_mismatch%'`) — отдельным шагом prod-исполнителем
(acceptance #5). В commit не входит.

## [styx-core 1.0.9] — 2026-07-01

По результатам эксплуатации Hermes 0.17.0 исправлены три проблемы
наблюдаемости и надёжности фоновых процессов (ADR § 62).
`styx-hermes` без изменений (1.0.9).

### Исправлено

- **self_state: ложный WARNING «styx-worker вероятно не работает» у
  спокойного агента.** В `channel_self_state` проверка возраста состояния
  шла раньше проверки нейтральности — idle-агент (near-neutral, у которого
  `apply_instant_decay` законно перестал писать новые decay-строки) со
  старым состоянием ловил age-WARNING «воркер мёртв» до того, как отработала
  бы тихая norm-ветка «агент спокоен». Cry-wolf: заглушал реальный сигнал
  мёртвого воркера. Переупорядочено: нейтральность (`norm <
  self_state_min_norm`) → тихий skip **независимо от возраста**; age-WARNING
  только для ненейтрального состояния (старая активная эмоция, decay которой
  не пишется — вот это настоящий сигнал проблемы). Вывод инжекта self_state
  не изменился ни в одном случае.
- **chat_json: терминальный крах на почти-JSON от локальной модели →
  залипание importance/usage/consolidation задач в `failed`.** `_parse`
  делал `json.loads` по всей строке `content`; локальная модель
  (qwen3:4b-local) вопреки уже включённому `format=json` иногда отдаёт
  валидный объект в обрамлении (markdown-fence, трейлинг-проза после `}`,
  `<think>`-блоки), и `OllamaTerminalError` уводил задачу в `failed` без
  ретраев (перезапуск не помогал). Добавлен защитный `_tolerant_json_extract`
  (transport-слой, чинит всех потребителей `chat_json` разом): fast-path
  чистого JSON → снятие `<think>`/fence → fall-forward по сбалансированным
  `{...}`-кандидатам слева направо (первый валидно-парсящийся, проходит мимо
  битого decoy перед реальным ответом). Реально-битый ответ (валидного
  объекта нет) остаётся терминальным. Примечание: `format=json` из ТЗ был
  уже включён — реальным фиксом стал именно защитный разбор.
- **memory_daily_consolidation: доброкачественная гонка supersede/delete
  трактовалась как ошибка.** `len(memories) < 2` после claim (источники
  кластера слиты/удалены другим apply-проходом между enqueue и claim)
  бросало `OllamaTerminalError` → задача `failed` терминально (10 задач
  залипло на проде). Консолидировать нечего — это ожидаемый исход гонки, а
  не сбой. Теперь — штатный skip-no-op (`HandlerResult`, `skipped_by_llm=
  True`, `log.info`), задача завершается `done`/skipped. Соседний
  `some_source_already_superseded` и настоящие ошибки (`schema_mismatch`,
  `embedder_unavailable`, `invalid_payload`) остаются терминальными.

### Гейты

Drift-sentinel **57/57** (0 drift); host styx-core **1292 passed / 0 failed**
(реальные PG+Ollama, за вычетом docker-stack integration-директорий);
точечные тесты трёх фиксов **73 passed** под `-W error::DeprecationWarning`
(0 новых warning); Docker in-container core **1506 passed / 13 design-skip**
(1 инфра-флейк `test_process_one_handles_transient_error_as_failed` — гонка
тестового claim с worker-pool живого daemon на общей БД, файл фиксом не
тронут, изолированно 3/3 green; тот же класс, что ADR § 53). Real-Ollama
`chat_json` e2e (`importance`/`classifier`/`sentiment`/`usage`) — зелёные.
Методология agent-team (3 dev ∥ → 3 ревьюера → адъюдикация ТЛ → свежий
фиксер → гейты).

### Развёртывание

После обновления `styx-daemon` оператор отдельно перезапускает зависшие
задачи `importance`, `usage` и `memory_daily_consolidation`
(`status=failed→pending`, `retry_count=0`).

## [styx-hermes 1.0.9] — 2026-07-01

Compat-валидация против **Hermes Agent v0.17.0** (тег `v2026.6.19`, ADR
§ 60). `styx-core` без изменений на этом релизе (1.0.8).

### Изменено

- **ABI-breaks не найдены.** `MemoryProvider` ABC и `pre_llm_call`
  hook-контракт побайтово идентичны v0.16.0; tool-dispatch (`add_provider`
  до `initialize()`, ADR § 54) — тот же таймінг, только номера строк
  уехали.
- Найден и проверен новый tool-injection гейт Hermes
  (`memory_provider_tools_enabled`) — по умолчанию пропускает `styx_*`
  тулы (`"memory"` не в `_DEFAULT_OFF_TOOLSETS`); подтверждено живым
  e2e (`styx_recall` вызван и вернул данные).
- Обновлены 3 докстринг-комментария в коде адаптера со ссылками на
  номера строк Hermes (без функциональных изменений).
- Протухший пин `styx-core==1.0.5` → **`==1.0.8`** (styx-core уже был
  1.0.8 к моменту этого релиза, из отдельной волны той же сессии).

### Гейты

Drift-sentinel 57/57 (0 drift); host styx-hermes 172/6-skip + styx-core
838/660-skip; Docker in-container styx-hermes 128/1-skip + core
1485/13-design-skip; live e2e (локальная Ollama `coding-model:latest`,
GLM/z.ai был недоступен на момент теста) — полный цикл `sync_turn` →
embed → `styx_recall` подтверждён на двух ходах.

## [styx-core 1.0.8] — 2026-07-01

Волна 35 follow-up: переформулировка 3 фраз `OCTANTS` (ADR § 59).

### Изменено

- **3 из 8 фраз в `channel_self_state` заменены** — читались коряво в
  шаблоне «Тебе сейчас X»: «оживлённо и уверенно» → «воодушевлённо и
  уверенно»; «мягко и расслабленно» → «умиротворённо и расслабленно»;
  «сдержанно и тяжело» → «тяжело и непреклонно». Остальные 5 не тронуты.
- `docs/HTTP_API.md` — попутно исправлен пропуск волны 35: пример ответа
  `/pre_llm_inject` всё ещё показывал старый `"Peer прозвучал: ..."`.

## [styx-core 1.0.7] — 2026-07-01

Волна 35: self-state expression channel (ADR § 58). `styx-hermes` без
изменений — чисто server-side, wire-протокол к Hermes не менялся.

### Изменено

- **Канал `channel_peer_vad` заменён на `channel_self_state`.** Раньше
  канал читал сырой VAD последней peer-реплики и генерил «Peer прозвучал:
  X» — описание собеседника. Теперь читает накопленное состояние агента
  (`emotional.state.read_last_state` — уже с decay и K_HOT-резонансом
  peer'а) и говорит от лица агента: «Тебе сейчас X». Закрывает открытый
  вопрос Q6/§21.1 (волна 7d) со ссылкой на IAmBook §29/§IX.
- **`dialogue_batch_consolidation.py`** — добавлен явно демаркированный
  user-only VAD-блок в промпт (усиление role-separation поверх уже
  существующей инструкции).
- Конфиг `peer_vad_enabled`/`peer_vad_min_norm`/`peer_vad_ttl_s`
  (`STYX_PEER_VAD_*`) удалён; новый `self_state_enabled`/
  `self_state_min_norm`/`self_state_max_age_s` (`STYX_SELF_STATE_*`).
  **Прод-деплой:** если Hermes-агент выставлял старые `STYX_PEER_VAD_*`
  ENV — переключиться на новые имена.

### Исправлено

- **User-only VAD-блок в batch-path не был ограничен по размеру** и
  приклеивался целиком к промпту каждого chunk'а — на большом backlog'е
  (окно > 85k символов) это давало HTTP 400 "exceeds available context
  size" на каждом chunk-вызове, причём неудачный tick не продвигал окно
  вперёд, гарантируя повторный и всё более тяжёлый отказ (потенциальный
  перманентный стопор consolidation). Добавлена граница
  `USER_ONLY_VAD_MAX_CHARS=18000` с обрезкой по хвосту.

## [styx-core 1.0.6] — 2026-07-01

Compat-доводка: `recall_memory_limit` — настраиваемый лимит memories в

Compat-доводка: `recall_memory_limit` — настраиваемый лимит memories в
salient-блоке (ADR § 57). `styx-hermes` без изменений.

### Добавлено

- **`StyxConfig.recall_memory_limit`** (+ `STYX_RECALL_MEMORY_LIMIT`) —
  override для `FullRecallConfig.memory_limit` (сколько memories попадает
  в salient-блок, инжектируемый через `prefetch()`/`build_salient_block()`
  каждый turn). Дефолт остаётся `6`. Fail-fast валидация диапазона `[1,
  20]` на этапе `load()` — по прецеденту `message_split_part_chars`; те же
  границы, что уже использует per-call override тула `styx_recall`.

## [styx-hermes 1.0.8] — 2026-06-15

Архитектурный фикс роли Styx в Hermes. `styx-core` без изменений (1.0.5).

### Изменено

- **Hermes-плагин больше НЕ регистрируется как context engine.** Прежний
  дизайн подменял собой штатный компрессор Hermes (`agent.context_compressor`)
  и гнал `should_compress()→True` каждый ход — Styx, будучи лишь малой
  частью контекстного окна, не имеет права управлять компрессией всего
  окна. Правильная роль Styx в Hermes — **memory-provider**: память
  подмешивается каналами provider'а — `prefetch` / `system_prompt_block`
  (per-turn, в system-prompt/инпут, messages-пары не трогает) + tools +
  `on_pre_compress` (Styx отдаёт, что сохранить в summary). Компрессию
  всего окна ведёт встроенный компрессор Hermes сам.
- **Устранена заглушка `[Result from earlier conversation …]` вместо
  результатов Styx.** Её ставил встроенный компрессор Hermes, когда
  Styx-движок не был выбран (стабил tool-результаты). Теперь память едет
  каналом инъекции и под компрессию `messages` не попадает.
- **`styx-hermes-setup --attach` больше не ставит `context.engine: styx`**
  и снимает его при ре-attach (config возвращается к штатному компрессору
  Hermes). Подключение Styx = `memory.provider: styx-memory` +
  `plugins.enabled += styx`.

### Удалено

- `styx_hermes.engine.context.StyxContextEngine` (и его тесты) — класс
  больше не используется.

## [styx-core 1.0.5] — 2026-06-15

Defect-fix `styx-core`. `styx-hermes` бампается следом (пин зависимости):
1.0.6 → 1.0.7.

### Исправлено

- **Salient-блок разрывал tool-пару при компрессии в середине
  tool-loop'а.** `StyxComposer.compress()` вставлял salient (role=user)
  через `_inject_salient_block(..., len(body)-1)` — на позицию ПЕРЕД
  последним сообщением окна, без учёта tool-пар. Когда `compress()`
  звался в середине tool-loop'а (до финального текста модели), хвост
  окна был tool-результатом, и salient вклинивался между
  `assistant(tool_calls)` и его `tool(result)`. Дальше (вне core)
  результат отрывался/дропался, осиротевший tool_call на следующем
  `/context/build` затыкался `STUB_TOOL_RESULT` (`"[Result from earlier
  conversation — see context summary above]"`) — симптом «заглушка
  вместо результата тула» в проде. Фикс: pair-aware позиция вставки
  (`_safe_salient_insert_index`) — для обычного хвоста (user/assistant-
  текст) позиция не меняется (cache-намерение вол. 26.5 сохранено),
  сдвиг влево только когда хвост — tool-группа. Найдено в боевой
  эксплуатации, воспроизведено на стенде. styx-core 1.0.4 → 1.0.5;
  styx-hermes 1.0.6 → 1.0.7 (бамп пина `styx-core==1.0.5`).

## [1.0.6] — 2026-06-14

Релиз `styx-hermes` — defect-fix routing tool-call'ов. `styx-core` без
изменений (остаётся 1.0.4).

### Исправлено

- `StyxMemoryProvider.get_tool_schemas()` теперь отдаёт статический каталог
  ядра до `initialize()` (fallback на `StyxMemoryCore.get_tool_schemas()`
  — чистый, без БД/HTTP). Раньше до init метод возвращал пустой список:
  Hermes строит routing-индекс `_tool_to_provider` в
  `MemoryManager.add_provider()` ДО `initialize()` (`agent_init.py:1101`
  vs `:1144`), поэтому индекс получался пустым и каждый `styx_*` tool-call
  падал в `Unknown tool` — при том что схема к моменту инжекта в модель
  (`agent_init.py:1176`, уже после init) была видна. Найдено live-e2e на
  Hermes v0.16.0.

## [1.0.5] — 2026-06-10

Релиз `styx-hermes` — совместимость с **Hermes Agent v0.16.0** (тег/образ
`v2026.6.5`). Compat-валидация по образцу § 47: ABI-breaks для внешнего
context engine / memory provider / transport **не найдены**, код адаптера
не менялся. `styx-core` без изменений (остаётся 1.0.4).

### Проверено против Hermes v0.16.0

- Изменения Hermes 0.15.2 → 0.16.0 на наших поверхностях: новый
  **опциональный** метод движка `should_defer_preflight_to_real_usage()`
  (base-default False, вызов через `getattr`-fallback — `StyxContextEngine`
  наследует базу, безопасно); статический fallback компакции
  `_build_static_fallback_summary` (внутренний, plugin `compress()` не
  затрагивает); `_EngineCollector.register_command` (slash-команды движков,
  опционально); synthetic package namespace для user-installed memory
  providers. Сигнатуры `update_model(api_mode=)` / `compress()` /
  discovery-пути — без изменений.
- **Батарея:** drift-sentinel **55/55** (4 якоря переехали — выверены
  вручную, +9 новых якорей 0.16.0); host-suite **174 passed / 6 infra-skip**;
  Docker in-container полная **180 passed / 0 skipped** + core-suite
  **1461 passed / 12 design-skip** (Postgres + Ollama); live e2e против
  официального образа `nousresearch/hermes-agent:v2026.6.5` — boot s6 чистый,
  `registered context engine: styx`, полный `hermes chat` turn (z.ai glm-5.1)
  → `POST /sync_turn 200`, обе реплики легли в `memories`.

### Исправлено

- **Протухший пин `styx-core==1.0.3`** в `pyproject.toml` styx-hermes —
  конфликтовал с актуальным styx-core 1.0.4 (бамп волны 34). Теперь `==1.0.4`.
- **`__version__ = "1.0.0"`** в `styx_hermes/__init__.py` отставал от
  pyproject с самого split'а (тот же класс дефекта, что healthz-фикс
  styx-core 1.0.4). Теперь синхронизирован: `1.0.5`.

### Изменено

- Дефолтный базовый образ test-стека и `Dockerfile.styx-hermes`:
  `nousresearch/hermes-agent:v2026.5.29.2` → **`v2026.6.5`**
  (`docker-compose.test.yml`, `ARG HERMES_IMAGE`).
- `docs/DEPLOYMENT.md`: примеры выверены против v2026.6.5; пример `healthz`
  отражает styx-core 1.0.4.

## [styx-core 1.0.4] — 2026-06-09

Defect-fix `styx-core` (волна 34). Боевой инцидент в продакшене 2026-06-09
(agent_id=main): `POST /memory_store` с `session_id`, которого нет
в `sessions`, ронял запись по `ForeignKeyViolation` → **HTTP 500, память
потеряна**, а постоянное per-agent соединение оставалось в aborted-state →
следующие запросы агента падали `InFailedSqlTransaction` до ближайшего
guarded-вызова. `styx-hermes` без изменений (остаётся 1.0.4).
**Закрывает запаркованный follow-up** из ревью § 46 («Аудит rollback-guard'ов
всех commit-сайтов»).

### Исправлено

- **FK→NULL деградация на пути `memory_store`.** Перед insert'ом
  `memory_store` и `_memory_store_routed` зовут новый
  `AgentScopedQueries.session_exists()` (`SELECT 1 FROM sessions WHERE id=%s`):
  если строки сессии нет — `log.warning` + деградация `session_id → NULL`
  (память сохраняется; NULL `session_id` штатен — FK `ON DELETE SET NULL`,
  877 рядов main уже такие). Выбор pre-check, а не catch-FK-retry:
  детерминизм (нет повторной вставки в aborted-транзакцию), стоимость —
  один indexed lookup до дорогого `embed()`.
- **Отравление постоянного соединения при ошибке записи.** Любой сбой
  write-блока на постоянном `self._conn` больше не оставляет соединение
  в aborted-state — единый rollback-guard откатывает транзакцию и
  пробрасывает исключение (route отдаёт 500, соединение остаётся рабочим
  для следующих запросов того же агента).

### Изменено

- **Хелпер `_guarded_write(label)`** (context-manager на `StyxMemoryCore`)
  инкапсулирует прежний ad-hoc паттерн `try/except → rollback → re-raise`
  (как в `sync_turn`/`ingest_single_message`).
- **Sweep всех write-входов на постоянном соединении под единый guard.**
  Обёрнуты ранее незащищённые (`memory_store`, `reinterpret_enqueue`,
  `ingest_experience`, `dialogue_save` 1-й блок, `confirm_usage`,
  `initialize` init-upsert), расширен частичный (`_memory_store_routed` —
  guard теперь на `auto_link`+`commit`), мигрированы уже-guarded ради
  единого паттерна (`sync_turn`, `ingest_single_message`, `ingest_document`,
  `handle_tool_call`).
- **Два HTTP-роута, коммитившие постоянный conn в обход `memory.py`**
  (найдены ревью), обёрнуты в `core._guarded_write(...)`: `POST /recall`
  (`recall.py`, recall_event commit) и `POST /link` (`relations.py`);
  `/link` дополнительно получил `session.write_lock` (guard зовёт rollback
  на shared conn → нужна сериализация).
- **Best-effort embed-after-commit фаза оставлена swallow** (НЕ re-raise):
  2-й embed-блок `dialogue_save` сохраняет локальный
  `try/except → rollback → swallow` (как `sync_turn`/`ingest_single_message`) —
  сообщение уже durably закоммичено в 1-м блоке, re-raise здесь был бы
  регрессией.

## [1.0.4] — 2026-06-03

Релиз `styx-hermes` (волна 33, multi-agent Hermes provisioning, этап 1).
Чистая установка Styx больше НЕ подключает ни одного профиля — образ
оставляет Styx установленным, но не подключённым ни к одному профилю
(все профили на штатной памяти Hermes); подключение к Styx стало отдельным
явным идемпотентным шагом. `styx-core`
без изменений (остаётся 1.0.3).

### Добавлено

- **Bundled styx-memory shim в образ.** Shim кладётся в образ как
  bundled-каталог `/opt/hermes/plugins/memory/styx-memory/` → memory
  discovery находит его из любого профиля без per-profile/per-base
  установки. Host-деплои продолжают пользоваться `styx-hermes-setup`
  shim-install (`--force`) — этот путь без изменений.
- **Идемпотентная attach-команда** `styx-hermes-setup --attach
  [--profile <name>]` — подключает Hermes-профиль к Styx патчем его
  `config.yaml`: `memory.provider: styx-memory`, `plugins.enabled += styx`
  (без дублей, существующие сохранены), `context.engine: styx`. Target:
  база (без `--profile`) — `<hermes_home>/config.yaml`; именованный —
  `<hermes_home>/profiles/<name>/config.yaml`. Перед патчем — файловый
  бэкап `config.yaml.bak.<ts>` (дословная копия исходных байт), только
  когда патч реально меняет файл; идемпотентный повтор — no-op, exit 0,
  без бэкапа. Нет `config.yaml` → чистая английская ошибка + nonzero
  exit, config НЕ создаётся.
- Объявлена прямая зависимость **`pyyaml>=6.0`** (attach читает/пишет
  `config.yaml`); раньше тянулась транзитивно.

### Деплой

- **Не подключён по умолчанию.** Cont-init авто-патч базы при старте убран из
  образа (`docker/styx-bootstrap.sh` ретайрен); подключение базы — теперь
  тоже явный `styx-hermes-setup --attach` (без `--profile`).

## [styx-core 1.0.3] — 2026-06-03

Минорный релиз `styx-core`. Новая админская CLI-команда
`styx rename-agent <old> <new>` (волна 32) — переименование `agent_id`
по всем agent-scoped таблицам. `styx-hermes` без изменений (остаётся 1.0.3).

### Added

- **CLI `styx rename-agent <old> <new>`** — переименование `agent_id`
  во всех таблицах со столбцом `agent_id` (этап 1 миграции agent-a/agent-b
  memorybox→styx: приведение `agent_id` к именам Hermes-профилей).
  Список таблиц **schema-driven** из `information_schema.columns`
  (не хардкод — инвариант волны 27: пропущенная таблица = расщеплённое
  `я`). Одна транзакция на все `UPDATE` (атомарность «всё-или-ничего»);
  UUID'ы (`memory_id`/`document_id`/`session_id`, граф
  `source_id/target_id`) не трогаются — эмбеддинги, граф, переосмысления,
  эмоц-снапшоты остаются байт-в-байт, cross-agent рёбра сохраняются.
  Existence-гард (`old` обязан существовать) + collision-refuse (`new`
  не должен иметь данных — слияние агентов не поддержано). `--dry-run`
  считает per-table counts без записи; `--yes` пропускает интерактивный
  confirm (для `docker exec`). Имена таблиц через `psycopg.sql.Identifier`
  (не f-string), значения — параметры. Логика — `commands/rename_agent.py`
  (`run_rename_agent`, caller-owned conn, не коммитит сам — как `reembed`).
  Операционная оговорка: прямая запись в БД, выполнять на неактивном
  агенте / рестартить daemon после (in-memory state осиротеет).

## [styx-core 1.0.2] — 2026-06-02

Минорный релиз `styx-core`. Новый HTTP-эндпоинт `POST /maintenance/reembed`
(волна 31) — backfill `memories.embedding` через HTTP. `styx-hermes` без
изменений (остаётся 1.0.3).

### Added

- **HTTP reembed-эндпоинт** `POST /maintenance/reembed` — host-агент в
  контейнере (ходит к Styx только по HTTP, docker.sock не примонтирован)
  сам добивает `embedding IS NULL`, а не только наблюдает счётчик
  `pending_indexing.memories` в `/analytics`. Дёргает тот же `run_reembed`
  (`commands/reembed.py`, волна 7e), что и CLI `styx reembed` — без
  дублирования логики. Sync-хендлер (FastAPI threadpool) не блокирует event
  loop на rate-limited embed-loop. Конкурентность — session-level advisory
  lock (key `9876543211`, отдельный от sweep `9876543210`): параллельный
  вызов получает `skipped: true`. Auth: `Depends(require_auth)` (Bearer как
  у `/ingest_experience`). Параметры — паритет CLI: `mode`
  (`null_only`/`all`), `agent_id`, `limit`, `dry_run`, `batch_size`,
  `rate_per_second`. Scope — только memories (chunks — follow-up).
  Контракт — `docs/HTTP_API.md` § `POST /maintenance/reembed`.

## [1.0.3] — 2026-06-02

Патч-релиз деплоя. Обёртка `styx-hermes` запускалась как entrypoint-wrapper
с `exec gateway run`, но официальный образ **`nousresearch/hermes-agent`**
(s6-overlay) НЕ держит `gateway` бинарём на PATH — его поднимает
s6-супервизор, а docker CMD маршрутизирует `main-wrapper.sh` в
`s6-setuidgid hermes hermes gateway run`. На s6-образе `exec gateway`
давал `exec: gateway: not found` → exit 127 → crash-loop. `styx-core`
daemon без изменений (остаётся 1.0.1) — `Dockerfile.styx-daemon` это не
затрагивает (slim-образ без s6).

### Fixed

- **HARD-BREAK деплоя на официальном s6-overlay образе Hermes.**
  Bootstrap переведён с entrypoint-wrapper на нативный **s6 cont-init.d
  hook** (`docker/styx-bootstrap.sh` → `/etc/cont-init.d/30-styx-bootstrap`).
  Скрипт делает только setup (styx-hermes-setup) + патч `config.yaml`
  (`memory.provider`/`plugins.enabled`/`context.engine`), **без `exec
  gateway`** — gateway поднимает сам s6. Хук выполняется как root в s6
  init ПОСЛЕ штатных `01-hermes-setup`/`015-supervise-perms`/
  `02-reconcile-profiles` (префикс `30-`), а setup+patch работают под
  `s6-setuidgid hermes` (файлы shim'а и config — владелец `hermes`).
  Shebang `#!/command/with-contenv sh` (восстановление контейнерного env).
- **Robustness: тихо-сломанный bootstrap на персистентном volume.**
  s6-overlay по дефолту (`S6_BEHAVIOUR_IF_STAGE2_FAILS=0`) НЕ халтит
  контейнер при падении cont-init — а `styx-hermes-setup --force` (rmtree
  shim'а) падал с EACCES, если HERMES_HOME-volume накопил root-owned
  `__pycache__` от прежних прогонов: контейнер поднимался «healthy», но
  shim не доустановлен → memory-провайдер молча неактивен → `sync_turn`
  не вызывался. Хук (бежит как root) теперь chown'ит `plugins/styx-memory`
  на hermes ПЕРЕД setup → rmtree всегда проходит. Healthcheck test-стека
  усилен: проверяет наличие `plugins/styx-memory/__init__.py` + патч
  `styx-memory` в config — половинчатый bootstrap виден как unhealthy.

### Changed

- **Деплой:** `docker/Dockerfile.styx-hermes` — base-образ по умолчанию
  `nousresearch/hermes-agent:v2026.5.29.2` (s6-overlay), bootstrap кладётся
  в `/etc/cont-init.d/30-styx-bootstrap` (вместо `/usr/local/bin/styx-bootstrap`).
- **Деплой:** `command` обёртки в проде — **дефолтный образа**
  `["gateway","run"]` (styx-bootstrap из `command` убран); в
  `docker/docker-compose.test.yml` test-сервис держится живым через
  `["sleep","infinity"]` (cont-init hook отрабатывает setup до CMD).
- **Docs:** `docs/DEPLOYMENT.md` синхронизирован — шапка `styx-core 1.0.1 /
  styx-hermes 1.0.3`, §5 `hermes ask`→`hermes chat -q` (в v2026.5.29.2 нет
  subcommand `ask`), новый §7.1 про s6 cont-init bootstrap, требование
  s6-образа для `HERMES_IMAGE` и `STYX_DATABASE_URL` у обёртки.

### Tests

- Smoke против официального s6-образа `nousresearch/hermes-agent:v2026.5.29.2`:
  контейнер стартует без crash-loop (нет `exec: gateway: not found`),
  `→ gateway is now running under s6 supervision`, `Using context engine:
  styx`, `StyxMemoryProvider initialized` (без `update_model TypeError`);
  config пропатчен идемпотентно (рестарт не задваивает `styx` в
  `plugins.enabled`), shim установлен с владельцем `hermes`.
- **Живой end-to-end** (стек postgres + styx-daemon + hermes-styx против
  официального s6-образа, провайдер z.ai `glm-4.6`): полный `hermes chat`
  turn → context engine styx → memory-провайдер styx-memory → `POST
  /agent/initialize 200` + `POST /sync_turn 200` (+ `auto_link`) → запись
  в `memories` (счётчик инкрементится). Robustness-харднинг проверен
  репродукцией: умышленно загрязнённый volume (root-owned `__pycache__`)
  ронял cont-init (exit 1) до фикса — после chown-харднинга cont-init
  `exited 0`, shim переустановлен (владелец hermes), контейнер healthy.

## [1.0.2] — 2026-06-02

Патч-релиз. Совместимость плагина `styx-hermes` с Hermes Agent **v0.15.2**
(образ v2026.5.29.2). Адаптер валидировался против v0.11/0.13; v0.15.2
добавил `api_mode` в ABC `ContextEngine.update_model` и зовёт его на старте
агента **без** try/except — HARD-BREAK. `styx-core` daemon без изменений
(остаётся 1.0.1).

### Fixed

- **HARD-BREAK инициализации под Hermes v0.15.2.**
  `StyxContextEngine.update_model` теперь принимает `api_mode` + `**kwargs`
  (v0.15.2 зовёт `update_model(api_mode=…)` без try/except на старте агента,
  `agent_init.py:1441/:1458`). `**kwargs` также на `compress` (поглощает
  host-овый `compress(force=…)` — иначе `focus_topic` терялся бы через
  degraded TypeError-retry путь Hermes) и защитно на
  `should_compress`/`update_from_response`/`on_session_reset`.
- **`StyxCodexTransport`** больше не ставит `prompt_cache_key` на путях
  GitHub Models / xAI Responses — гейтит по `is_github_responses` /
  `is_xai_responses`, как Hermes-default (`codex.py:158`).

### Changed

- Пин `styx-core` в `styx-hermes` поднят до `==1.0.1`.
- `_agent_session.set_session` логирует warning при замене session на
  другой `agent_id` (one-process-one-agent, Q20; замена остаётся намеренной).
- **Деплой:** `docker/styx-bootstrap.sh`, `styx-hermes-setup` и
  `docs/DEPLOYMENT.md` выставляют/документируют `context.engine: styx` —
  без него Hermes v0.15.2 берёт встроенный compressor: Styx-движок
  зарегистрирован, но **не выбран**.

### Tests

- Engine-тесты транспортов (`test_transport`, `test_codex_transport`)
  переписаны под host-agnostic split (классы из `styx_hermes.engine.transport`,
  `agent_id` через `_agent_session`); добавлен regression-тест
  `StyxContextEngine` (`api_mode` HARD-BREAK + `compress(force=)`); удалён
  pre-split `test_e2e_smoke.py` (рушил коллекцию всего suite; intent покрыт
  `integration/test_real_plugin_discovery.py`).

Валидация: host 159 passed / 6 infra-skip / 0 failed; hermes-drift 0/46
против v0.15.2; полный Docker-integration smoke против Hermes v0.15.2 —
**PASS** (live `hermes chat` активировал styx-движок без `update_model`
TypeError; transports + hook + daemon-pipeline отработали).

## [1.0.1] — 2026-05-20

Патч-релиз. Устранён боевой инцидент `memories_content_length_check`:
документ, большое сообщение и память разведены по правильным каналам
вместо общего turn-write-path.

### Fixed

- **Боевой инцидент `memories_content_length_check`.** User-реплика
  15090 символов (документ-Markdown с вложением), приехавшая
  turn-каналом, роняла запись по CHECK constraint'у и оставляла
  daemon-соединение в aborted-state до рестарта. Исправлено в трёх
  слоях:
  - **rollback-guard**: блок insert+commit в `sync_turn` /
    `ingest_single_message` обёрнут в try/except — при любой ошибке
    `rollback()`, соединение остаётся рабочим.
  - **core-инвариант**: `insert_message` **и** `insert_memory` бросают
    `ContentTooLongError` при `content` длиннее лимита — симметричная
    страховка до CheckViolation на обоих write-path'ах.
  - **split больших реплик дневника**: реплика (user/assistant)
    длиннее `STYX_MESSAGE_SPLIT_PART_CHARS` режется на N рядов
    `memories` того же role/session (дневник = речь целиком; IAmBook
    §V), группа помечается `msg_group`/`part`/`parts`; `StyxComposer`
    и `recent_messages` пересобирают группу обратно в один блок,
    группа не режется на границе `LIMIT`.
- **Перехват вложений не теряет данные при сбое ingest.** Если
  `/ingest_document` для media-вложения не отработал (файл не
  резолвится / TTL-cleanup / endpoint упал), OpenClaw plugin
  оставляет маркер вложения в turn-тексте вместо вырезания —
  вложение деградирует в обычное сообщение дневника, а не исчезает
  молча.
- **Валидация `message_split_part_chars`.** `config.load()` отвергает
  на старте конфигурацию, где `STYX_MESSAGE_SPLIT_PART_CHARS`
  не строго меньше лимита `memories.content` (2400) — иначе сплиттер
  выдавал бы части сверх CHECK constraint'а. Fail-fast, не clamp.

### Changed

- **Документ ≠ память (IAmBook §V).** `/ingest_document` теперь
  создаёт tail-memory с **маркером акта** архивации («я положил в
  архив документ такого-то рода» — тип/происхождение/о чём/ссылка),
  вместо «no tail-memory» волны 28. Содержание документа в память не
  входит — только акт.
- **Async ingest больших документов.** Документ с числом chunks
  больше `STYX_DOCUMENT_INGEST_ASYNC_CHUNK_THRESHOLD` ingest'ится
  через worker pool (новый handler `document_chunk_embed`): chunks
  INSERT'ятся с `embedding=NULL`, endpoint возвращается быстро.
- **OpenClaw plugin** перехватывает media-вложения turn'а
  (`media://inbound/...`) и шлёт документ documents-каналом
  (`/ingest_document`), в turn-текст подставляя только ссылку —
  документ не едет turn-каналом как 15K-символьный текст. Требует
  общего media-root между styx-daemon и OpenClaw-хостом
  (см. `docs/DEPLOYMENT.md` § 4.4).

## [1.0.0] — 2026-05-13

Первый публичный релиз.

Styx — инженерная реализация Locus: непрерывной среды между обращениями
к LLM, в которой разворачивается линия `я` агента. Подробности
концепции и архитектуры — в [`README.md`](README.md).

В релиз входит:

- **`packages/styx-core/`** — host-agnostic ядро + HTTP API daemon
  (FastAPI). Long-tier memory (PostgreSQL + pgvector), three-tier
  composer (active suffix / hot / long), background workers
  (importance scoring, lifecycle, classifier, sentiment, dialogue
  consolidation, reinterpret apply, memory consolidation,
  relation decay).
- **`packages/styx-hermes/`** — Hermes Agent plugin. Тонкий HTTP
  клиент к daemon'у. Регистрирует MemoryProvider, ContextEngine,
  Transport, `pre_llm_call` hook.
- **`extensions/styx/`** — OpenClaw plugin (TypeScript). 17 LLM
  tools, ContextEngine lifecycle bridge, 4 LLM-runbook skills.
- HTTP API (~30 endpoint'ов): lifecycle, composer, recall,
  search_archive, dialogue (5 routes), relations + graph traverse,
  reinterpret, ingest (experience + document), explain (3 modes)
  + analytics + confirm_usage. Контракт —
  [`docs/HTTP_API.md`](docs/HTTP_API.md).
- Memory markers taxonomy (`<styx-{salient,recall,archive,
  dialogue,relations,explain,working-set}>`) для различения
  source-канала инжекта в LLM-input'е.
- Document pipeline (PDF / DOCX / XLSX / Markdown / plain text)
  через pure-Python parsers.

Технологический стек: Python 3.11+, PostgreSQL 18 + pgvector,
Ollama (`embeddinggemma:300m-qat-q8_0` + `qwen3:4b-local`),
FastAPI, TypeScript.

Совместимость: Hermes Agent v2026.4.30+ (тестировалось до
v2026.5.7), OpenClaw v2026.5.3+.
