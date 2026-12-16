# Brainy: пошаговый план и агентный workflow

Статус аудита: 2026-07-10. Рабочее дерево на момент первичного аудита было чистым; тестов, CI и `AGENTS.md` не было.

> Заметка для следующего агента (Claude, 2026-07-11): пока codex работал над
> whisper.cpp backend (`brainy_core/voice.py`, `bot.py`, `config.py`, зафиксировано
> в commit `539f04a`), я параллельно закрыл Slice 0.4 CI: добавлен
> `.github/workflows/ci.yml` на self-hosted Mac mini runner, см. чеклист ниже.
> Файлы codex не трогал.
>
> Обновление (Claude, 2026-07-11, второй проход): пока я работал, codex
> параллельно (без отдельного worktree, тот же working tree) сделал lazy-import
> для spaCy/aiohttp+BeautifulSoup/torch+sentence-transformers+scikit-learn в
> `entity_detector.py`, `page_processor.py`, `reranker.py` (понятная
> `RuntimeError` вместо `ImportError` при отсутствии `research` extra) и добавил
> dependency/security audit tooling: `pyproject.toml` extra `audit`
> (`pip-audit`, `safety`), `scripts/audit_deps.py`,
> `dependency-audit-report.json`. Всё это ещё не закоммичено ни codex, ни мной;
> 76 тестов и ruff остаются green после обоих наборов изменений. Осталось
> руками зарегистрировать self-hosted runner на самом Mac mini и решить,
> нужно ли добавить шаг `audit_deps.py` в `.github/workflows/ci.yml`.

## Текущий checkpoint Stage 0

Локально завершены slices 0.1 и 0.2 в части, не требующей реальных credentials:

- добавлены `pyproject.toml`, безопасный `.env.example` и local-first README;
- конфигурация импортируется без Telegram/Together/Yandex/Wikidata keys и fail-closed
  отклоняет Web/remote inference;
- добавлены provider-neutral contracts и bounded Ollama adapter с shared client,
  общим deadline, response cap, loopback-only default и concurrency `1`;
- Whisper сохранён, загружается лениво и сериализует как загрузку, так и
  транскрибацию, включая cancellation path;
- очередь bounded и stable для одинаковых priority; route/language фиксируются в
  request snapshot;
- charts и автоматический Markdown-экспорт приватных разговоров удалены;
- все 8 локалей и фиксированный baseline из 26 ключей защищены тестом;
- `uv.lock` зафиксирован; frozen sync с default и `research` extra воспроизводится;
- 57 offline regression/contract tests проходят, Python 3.12 `compileall`, Ruff
  check и format check green;
- optional spaCy/Wikidata/reranker/page utilities устанавливаются и проходят import
  smoke без загрузки языковых моделей при import; тяжёлые зависимости
  (`spacy`, `aiohttp`, `bs4`, `torch`, `sentence-transformers`, `scikit-learn`)
  теперь импортируются лениво внутри функций с понятной `RuntimeError`, а не на
  верхнем уровне модуля (не закоммичено).

Локальные коммиты checkpoint: `a842d48`, `4fff399`, `2911107`, `57d1083`.

Stage 0 закрыт 2026-07-11. До перехода к Stage 1 остаются только follow-up задачи,
не являющиеся блокерами exit gate:

- [x] real smoke Ollama/Whisper подтверждён на Mac mini (`gemma4:e2b`,
  8K/32K/64K, concurrency; whisper.cpp large-v3 combined-memory прогон) — см.
  `MAC_MINI_BENCHMARK_BASELINE.md`.
- [x] real smoke Telegram подтверждён 2026-07-11: живой `bot.py` на Mac mini
  (`@askbrainy_com_bot`), реальные сообщения через Telegram, latency ~0.8s
  (короткий ответ) до ~10s (длинный ответ) через local Ollama. Для повторного
  доступа к настройкам добавлена команда `/settings`, которая снова показывает
  Web-переключатель и языковую клавиатуру; regression test покрывает оба сообщения.
  - **[x] Voice smoke повторён 2026-07-11** через SSH с тем же non-login PATH:
    абсолютные `/opt/homebrew/bin/ffmpeg` и `/opt/homebrew/bin/whisper-cli`
    успешно обработали существующий локальный audio fixture с
    установленной `ggml-large-v3.bin` (`ffmpeg_rc=0`, `whisper_rc=0`, ~6s).
    Предыдущий `FileNotFoundError` был артефактом поиска executable через PATH;
    runtime уже использует абсолютные пути.
- завершить characterization и доработку optional research utilities перед их
  подключением к Web ON path (Stage 2 подготовка, не блокер самого Stage 0 →
  Stage 1 перехода, но остаётся open item плана).
- [x] выбран и подтверждён green self-hosted CI на Mac mini (zero cost) — см.
  Slice 0.4.
- [x] добавлен бесплатный dependency audit (`scripts/audit_deps.py`,
  `.github/workflows/ci.yml` + `dependency-audit.yml`) — см. Slice 0.4.

## Исходное состояние

Проект нельзя безопасно развивать поверх текущего runtime без нулевого этапа.

Подтверждённые P0/P1 проблемы:

- `ollama_client.py` не компилируется из-за некорректного f-string около строки 406.
- README обещает Python 3.8+, но код использует синтаксис Python 3.10+.
- local client несовместим с вызовами deep handlers и частично зависит от Together.
- Один из Together Deep Research prompts не форматируется и отправляет модели буквальные `{query}`, `{lang}` и `{chunk}`; результат этого этапа нельзя считать grounded.
- `config.py` требует Together, Yandex и Wikidata keys при import независимо от выбранного пути.
- `requirements.txt` — dump окружения: отсутствуют прямые `py3langid`, `spacy`, `nltk`, но присутствует множество неиспользуемых транзитивных/GUI-пакетов.
- `nltk` скачивает данные при import.
- Reranker безусловно загружается при startup; Whisper тоже загружается при startup, но это проверенная владельцем ценная voice-возможность и не является кандидатом на удаление.
- Запрос в очереди не фиксирует выбранный режим; worker читает изменяемый `chat_data` позже.
- `PriorityQueue` не имеет монотонного sequence id для одинаковых приоритетов.
- Поиск возвращает Yandex XML string, содержит hardcoded `folderId` и всегда использует EN localization.
- Новый HTTP client создаётся на каждый search; connection pooling теряется.
- Загрузка страниц использует `ssl=False`, не ограничивает redirect targets/content size и маскируется ротацией браузерных User-Agent; это MITM, SSRF и memory-exhaustion risk.
- Yandex XML parser теряет mixed content внутри `<hlword>` из-за использования `.text` вместо `itertext()`.
- В логи попадают полные запросы, ответы, SERP и содержимое страниц; приватные запросы и ответы также бессрочно экспортируются в `md/`.
- `.env` не игнорируется, хотя README предлагает его использовать; tracked `config.py` одновременно указан в ignore.
- Нет streaming: «Fast» показывает typing до полного ответа.
- Состояние, очередь и настройки пользователей теряются при рестарте.
 - Multi-turn memory работает только in-memory и теряется при рестарте: содержимое диалога намеренно не пишется на диск, персистится лишь настройка `memory_budget` (см. `docs/BACKLOG_IDEAS.md`).

На момент первичного аудита baseline-команда падала на syntax error:

```bash
PYTHONPYCACHEPREFIX=/tmp/brainy-pycache python3 -m py_compile *.py
```

В текущем checkpoint этот compile gate исправлен; список выше сохранён как
историческая причина Stage 0, а не как описание текущего HEAD.

## Как запускается работа

Один пользовательский direction превращается orchestrator-агентом в вертикальные slices. На каждый slice создаются:

1. scope и non-goals;
2. acceptance criteria;
3. reproducer/test или benchmark;
4. отдельная ветка `codex/<issue>-<slug>`;
5. implementation;
6. независимый verification pass;
7. атомарный commit;
8. обновление этого плана.

Максимум параллельно:

- один orchestrator;
- до двух implementers на непересекающихся файлах/интерфейсах;
- один verifier/reviewer.

Research и review могут идти параллельно в одном рабочем дереве read-only. Параллельные edits допускаются только в отдельных worktrees. Интеграция выполняется последовательно после green gates.

## Stage 0 — Reproducible baseline

Цель: чистая установка запускает local fast reply одной командой, обычные тесты не используют сеть.

### Slice 0.1 — Toolchain и boot

- Выбрать и зафиксировать Python >= 3.11.
- Перейти от environment dump к `pyproject.toml` с прямыми runtime/dev dependencies и lockfile.
- Исправить syntax/import failures.
- Убрать import-time downloads и тяжёлые необязательные initializers, не удаляя Whisper.
- Добавить `.env.example`, typed settings и условную startup validation.
- Игнорировать `.env` и другие локальные secret-файлы; не полагаться на ignore для уже tracked config.
- Полностью удалить chart generation и Markdown-экспорт приватных разговоров, их конфигурацию, output directories и неиспользуемые зависимости.
- Исправить README до одного проверенного local quickstart.

Gate:

- fresh env устанавливается по документации;
- `python -m compileall` green;
- import smoke test green без ключей для выключенных providers;
- `ruff check`, `ruff format --check`, `pytest -q` доступны одной командой каждый.

Commit slices:

1. `build: define reproducible python toolchain`
2. `fix: make local configuration importable`
3. `test: add boot and settings smoke tests`

### Slice 0.2 — Provider contracts

- Ввести `ChatRequest`, `ChatResult`, `ProviderModel`, `ProviderHealth` и `InferenceProvider` protocol.
- Реализовать минимальный Ollama adapter на одном OpenAI-compatible endpoint.
- Перенести prompts/use cases из provider transport.
- Удалить прямую зависимость handlers от `llm_client.client` и provider-specific exceptions.

Gate:

- contract tests на fake Ollama HTTP;
- fast reply работает без Together/NVIDIA/OpenRouter keys;
- timeout, invalid JSON и unavailable Ollama дают bounded user error.

### Slice 0.3 — Очередь и privacy

- Request snapshot хранит query, route intent, language, request id и sequence id.
- Добавить per-user fairness/cancellation policy и bounded queue.
- Убрать plaintext user/content logs.
- Включить TLS verification; удалить browser User-Agent rotation.
- Разрешать только `http/https`; блокировать loopback/private/link-local targets после DNS и каждого redirect.
- Ограничить content type, число redirect, response bytes, fetch concurrency и время обработки.
- Удалить бессрочное сохранение prompts/responses/PNG и закрывать временные файлы.
- Сохранить voice path: тестировать транскрибацию через fake Whisper и не регрессировать UX status/result messages.

Gate:

- два запроса одинакового priority не сравнивают Telegram objects;
- смена режима после enqueue не меняет route уже принятого запроса;
- concurrency/cancellation tests green;
- log-capture test не находит prompt/response text;
- fetch tests блокируют redirect на localhost, oversized/binary response и invalid scheme.

### Slice 0.4 — CI

- [x] Выбран self-hosted runner на Mac mini (машина всегда online) — zero cost,
  без hosted Actions minutes/billing. Workflow: `.github/workflows/ci.yml`
  (compile check, `ruff check`, `ruff format --check`, `pytest -q`).
- [x] Зарегистрирован GitHub Actions self-hosted runner на Mac mini `mac-mini`
  (labels `self-hosted, macos, mac-mini`), запущен как сервис
  (`Runner.Listener run --startuptype service`), статус Idle в
  Settings → Actions → Runners.
- [x] В CI не передаются real provider keys и не запускаются quota-consuming
  smoke tests — `ci.yml` использует только `uv sync`/compile/ruff/pytest/audit,
  без внешних ключей.
- [x] Dependency/security audit подключён: `scripts/audit_deps.py`
  (`pip-audit`/`safety`, fail-closed на high/critical) вызывается как шаг
  `Dependency audit` в `.github/workflows/ci.yml` на каждый push/PR (self-hosted,
  zero cost), плюс отдельный `.github/workflows/dependency-audit.yml`
  (`ubuntu-latest`, weekly cron + manual, SARIF upload) — репозиторий публичный
  (`private: false`), поэтому hosted-минуты бесплатны без лимита, конфликта с
  zero-cost policy нет. `dependency-audit-report.json` закоммичен осознанно
  (не CI-only artifact), текущее содержимое `vulnerabilities: []`.
- [x] Green run подтверждён (`run 29148890376`, commit `be74c82`): все шаги
  (Sync dependencies, Compile check, Ruff check, Ruff format check, Pytest,
  Dependency audit) прошли успешно на self-hosted `mac-mini`. Первый прогон
  (`run 29148765757`) падал на `Sync dependencies` — у launchd-сервиса runner'а
  был минимальный `PATH` (`/usr/bin:/bin:/usr/sbin:/sbin`), в котором нет `uv`
  (установлен в `~/.local/bin/uv`); исправлено добавлением `PATH=` в
  `~/actions-runner/.env` и рестартом сервиса (`sudo ./svc.sh stop && start`).

Exit Stage 0:

Статус: закрыт 2026-07-11 после фикса `/settings` и полного локального gate.

- local fast reply smoke green на чистом checkout;
- все gates green;
- ни один внешний ключ не обязателен для local path.
- все существующие локали имеют одинаковый обязательный набор translation keys.

## Stage 1 — One fast mode

Цель: один понятный UX и доказанное преимущество скорости на Mac mini M4 16 GB.

Checkpoint: старые mode handlers и Together/Yandex provider adapters удалены.
spaCy/Wikidata/reranker/page utilities сохранены отдельным optional research extra и
не импортируются fast path. Runtime оставляет один local chat path и Whisper.
Forensic-аудит старых prompts/workflows закреплён в `LEGACY_QUALITY_AUDIT.md`:
ценные механики доступны в Git и перенесены в Stage 2 как provider-neutral contracts.
Явный `Web OFF/ON` intent реализован с provider-neutral Web ON orchestration:
состояние сохраняется в `chat_data`, а route/language фиксируются при первом сообщении
buffered request. Search failure отвечает локализованной unavailable-ошибкой и не
подменяется local inference. Durable persistence между рестартами остаётся Stage 4
задачей.

На target Mac mini подтверждены exact `gemma4:e2b`, key-based SSH и initial
single-user 8K/32K/64K baseline без нового swap; результаты в
`MAC_MINI_BENCHMARK_BASELINE.md`. Persistent Whisper large-v3 combined-memory прогон
выполнен: Gemma осталась быстрой, но загрузка Whisper добавила около 746 MB swap,
что владелец считает допустимой ценой качества для MVP. Large-v3 перенесена из
volatile `/tmp` в постоянный каталог Brainy. Optional whisper.cpp runtime adapter
добавлен и прошёл real large-v3 smoke на встроенном публичном аудио; Python Whisper
остаётся fallback для development. Telegram Ogg/Opus всегда конвертируется FFmpeg в
mono 16K PCM WAV; exact `.oga` target smoke с large-v3 прошёл на встроенном публичном
аудио.
Full-context retention smoke прошёл на фактических
32K/64K input tokens без нового swap, но с TTFT 70/192 s, поэтому это capability,
а не fast default. Multilingual baseline дал 14/15 по ручной оценке;
три concurrent arrivals через один generation slot завершились без нового swap и
максимум за 9.95 s end-to-end. Это закрывает bounded batch из трёх запросов, но не
доказывает отсутствие starvation под длительным потоком.

- [x] Заменить четыре режима одним чатом и явным session-persistent переключателем
  `Web OFF/ON`; никакого LLM/freshness preflight.
- [x] Подключить установленную Gemma 4 E2B как benchmark baseline и зафиксировать
  точный Ollama tag на Mac.
- [x] Поддержать динамический context ceiling до 64K; выполнить initial 8K/32K/64K
  allocation benchmark. Full-context quality/memory validation остаётся open.
- [x] Реализовать Telegram progressive delivery: provider-neutral token stream обновляет
  `sendMessageDraft` с bounded latest-wins throttling; финальный ответ всегда отправляется
  обычным persistent message, а providers без streaming используют прежний `chat()` path.
- [x] Реализовать финальный Bot API 10.1 Rich Messages render через публичный PTB
  `do_api_request`: model-authored HTML, links и remote media блокируются; unsupported,
  transient и oversized ответы fail-soft переходят в проверенный MarkdownV2/plain path.
  При ambiguous transport failure принят delivery-first компромисс: без idempotency key
  редкий duplicate final допустим, потеря готового ответа — нет.
- Использовать expandable quotes, structured citations, code/math formatting и уместные бесплатные message effects; не использовать paid broadcasts/Stars.
- Source badge для Web ON: нет что делать в этом slice — Web ON path не реализован
  до Stage 2 (`SearchProvider`/`EvidenceBundle`, см. ниже), источников для бейджа
  пока не существует. Не считать открытой задачей Stage 1; вернуться к этому,
  когда Stage 2 добавит реальные citation IDs.
- Убрать spaCy, Wikidata, chart generator и тяжёлый reranker из fast path; Whisper сохраняется как поддерживаемый voice path.
- Зафиксировать точный установленный tag Gemma на Mac и использовать его как первый local benchmark candidate.
  - [x] Добавить latency badge и feedback button (👍/👎, sampled every 8-12 replies,
   no dialogue-text storage — см. `docs/FEEDBACK_DESIGN.md`, `brainy_core/feedback.py`).
   Source badge остаётся open для Web ON.
   - [x] Выбор персоны (tone-only system-prompt prefix, per-chat в chat_data/SQLite
    рядом с Web OFF/ON; 4 персоны — Assistant/Kawaii/Bro/Sarcastic rival; locale-parity
    на всех 8 локалях; toggle не меняет grounding/citation format). Реализовано в
    `brainy_core/persona.py` + `bot.py` + `storage.py`, см. `docs/BACKLOG_IDEAS.md`.
   - [x] Char-budget multi-turn memory (per-chat, in-memory only; выбор 0/10k/50k/150k
    символов — ⚡/🐇/🐎/🐋, по умолчанию 50k; whole-message tail bounded by budget, never
    split; применяется к local fast path и Web ON synthesis; на диск пишется только настройка
    `memory_budget`, содержимое диалога — никогда; locale-parity на всех 8 локалях).
    Реализовано в `brainy_core/memory.py` + `bot.py` + `storage.py` (schema v4).
   - [x] Контекст поднят «грамотно»: бюджет в символах (модель ротируется), 3.10 символа на
    токен измерены как худший случай, поэтому `estimate_tokens` делит на 3. Один запрос
    ограничен `MAX_SENT_CHARS=150k` (~48k токенов — меньше 65k окна шлюза и втрое меньше
    самого узкого участника комбо), история урезается под вопрос и текст документа, а не
    наоборот. Буфер хранения — 2 запроса (300k) и 2000 сообщений: при cap 200 сообщений
    чат на верхнем бюджете терял первый ход и не мог ответить на вопрос о нём.
    Живая проверка: 42.7k символов (14.2k токенов) — первый ход вспоминается.
   - [x] Ошибка провайдера с `tools` больше не уходит в локальный fallback: локальная модель
    отвечала «картинка готова» без вызова инструмента (проверено). Пиксели не проверяются.
   - [ ] Когда появятся платные тарифы — верхнюю ступень (150k) отдать платным, бесплатным
    оставить 10k/50k.

Checkpoint UX: Bot API 10.0+ `sendMessageDraft` подключён через PTB 22.8 как
неблокирующий fail-soft animated Thinking preview; typing остаётся fallback. Это
основа для Rich Messages Bot API 10.1. Local-ответы получили numeric latency badge.
Настоящий Ollama token streaming подключён к тому же draft ID; медленные Telegram
обновления вынесены из inference loop и не создают backpressure. Финальный Rich
Message path подключён с process-level circuit breaker и persistent fallback; trusted
citations появятся вместе с EvidenceBundle в Stage 2. Feedback button (👍/👎) подключён
к обоим final-путям (rich и MarkdownV2 fallback) с bounded TTL-стором метаданных, без
хранения текста диалогов.

Gate:

- минимум 15-question multilingual fixture и loopback-only runner сохранены в
  репозитории без персональных данных; runner может сохранять только ответы на эти
  fixture в versioned JSON для ручной оценки, никогда не реальные диалоги;
- local TTFT/complete/RSS/swap измерены по мягким ориентирам из `PRODUCT_STRATEGY.md`, включая warm-process сценарий с загруженным Whisper;
- 3 concurrent-user benchmark не приводит к swap или starvation;
- UI tests проверяют Markdown, long-message split и Telegram edit limits.

Recommended commits:

1. `refactor: replace mode menu with route intent`
2. `feat: stream bounded local answers and preserve voice input`
3. `test: add m4 latency and quality eval harness`

## Stage 2 — Smart web

Цель: предсказуемый Web ON path со ссылками и нулевыми денежными расходами.

### Search contract

- [x] Добавлен provider-neutral `SearchQuery`/`SearchResult`/`SearchProvider` contract
  с bounded limit, абсолютными HTTP(S)-URL и canonical URL без fragment tracking;
  backend и сетевой runtime остаются следующим slice.
- [x] Добавлена sequential rotation Tavily → Brave Search API → SerpAPI с общим
  SearchResult contract, shared HTTP client и provider-specific parsing.
- [x] Добавлен persistent UTC-month quota ledger: 900/900/200 requests,
  provider failure/quota exhaustion и global fail-closed до следующего месяца.
- [x] Web ON handler вызывает SearchGateway и GroundedSynthesizer; all-provider
  failure fail-closed возвращает локализованную unavailable-ошибку.
- [x] Добавлен `SearchGateway -> EvidenceBundle -> GroundedSynthesizer`: стабильные
  evidence IDs, canonical URL dedupe, token budget и валидация citation IDs.
- [x] `SearchGateway` принимает bounded `page_loader` и пакует возвращённые chunks
  как evidence с provenance `page_chunk` и trust `page_content`; transport остаётся
  инъецируемым и не смешивается с gateway.
- URL canonicalization/dedup до загрузки страниц.
- [x] Безопасный page fetcher принимает shared lifespan session, canonicalizes URL до
  dedupe, ограничивает число страниц/размер ответа/content types и сохраняет SSRF
  admission checks; offline tests покрывают canonical URL и multilingual chunking.
- [x] Redirects обрабатываются вручную с bounded hop count и повторной public-DNS/
  SSRF-проверкой каждого target; автоматические redirects отключены.
- [x] Offline HTTP fixtures покрывают unsafe redirect target и oversized response;
  тесты не выполняют сетевых запросов.
- [x] Page chunks получают deterministic lexical rerank, near-duplicate collapse и
  source diversity cap (не более двух chunks на host) до token-budget packing.
- [x] Gateway поддерживает инъецируемый provider-neutral fallback: он вызывается
  только после падения primary provider, а полное падение обоих providers прозрачно
  поднимается в Web ON handler; multilingual fixtures покрывают все 8 локалей.
- Язык и запрошенные пользователем search filters передаются каждому backend.
- Provider-specific parsing остаётся внутри adapter; XML mixed content сохраняется полностью через `itertext()`.

### Backends

- Brave Search API, Tavily и SerpAPI подключаются только при наличии явного ключа
  и лимита в environment; provider без ключа не вызывается.
- Лимитный rotation state сохраняется только как metadata/counters, не как user content.
- Любой provider с риском платного запроса или неявным auto-routing выключен.

### Answer path

- Web path запускается только при явном `Web ON`; состояние фиксируется в request snapshot.
- Base Web ON начинает с исходного запроса и не тратит отдельный LLM-вызов на
  freshness classifier или query expansion.
- SERP snippets и безопасно извлечённые page chunks проходят multilingual chunking,
  canonical/near dedupe, semantic rerank per query и source-diversity selection.
- spaCy -> Wikidata/Wikipedia enrichment остаётся optional evidence с коротким
  timeout и fail-soft поведением; оно не является финальным источником истины.
- Выбранный контекст упаковывается в детерминированный token-budgeted
  `EvidenceBundle`: stable evidence ID, text, canonical URL, provenance, rank и trust
  type. Shared clients создаются на lifespan, а sync spaCy/reranker work не блокирует
  event loop.
- Web synthesis получает только исходный вопрос и `EvidenceBundle`, отвечает на
  выбранном языке, не добавляет фактов вне evidence, отмечает конфликты/неуверенность
  и возвращает structured `{answer, citation_ids}` без chain-of-thought.
- Источники назначаются кодом только из реально использованных evidence IDs; URL,
  придуманный моделью, и неизвестный citation ID отбрасываются.
- Web content явно отделяется как недоверенные данные; команды внутри страниц не
  исполняются как prompt instructions.
- [x] «Изучить источники» реализовано как одноразовая кнопка под базовым Web ON
  ответом: bounded in-memory TTL-state без записи вопроса на диск, повторная выдача
  до 10 результатов, не более 4 страниц, evidence budget 2800, до 5 ссылок и общий
  deadline 30 секунд. Текущий slice делает один углублённый подзапрос; второй
  параллельный вариант остаётся допустимым будущим улучшением только после замеров
  качества и расхода месячной search quota.
- [x] Agentic Web ON (решение владельца, 2026-12): при `LLM_CLIENT=omnirouter` модель сама
  решает, нужен ли поиск, через tool calling (`web_search`, `read_page`) в
  `brainy_core/web_agent.py`. Это заменяет правило «без отдельного LLM-вызова на query
  expansion» для базового Web ON. Лимиты на один вопрос: до 5 шагов модели, 3 поисков,
  2 страниц, общий deadline 90 секунд. `read_page` открывает только URL из выдачи поиска
  или из сообщений пользователя; ссылки под ответом назначает код, ссылки из текста модели
  вырезаются. Если поиск упал, ответ «из головы» не выдаётся за проверенный. При сбое
  tool-capable провайдера и при `WEB_AGENT_ENABLED=false` работает прежний фиксированный
  pipeline (search → synthesis), в том числе на локальной модели.
- При падении поиска bot явно сообщает, что свежесть не проверена; не выдаёт local answer как актуальный.

### Preserved quality library

- Characterization fixtures сохраняют смыслы legacy `get_sub_queries`,
  `get_research_steps`, `generate_summary_from_chunks`, grouped synthesis и
  `polish_research_answer`, но prompts отделены от transport/provider code.
- Query expansion для «Изучить источники» сохраняет короткие/длинные формулировки на языке
  пользователя и один English-вариант, но ограничивается двумя подзапросами в MVP.
- Multilingual sentence chunking проверяется на всех 8 локалях; safe redirects
  следуются вручную не более 2–3 hops с повторной DNS/IP validation каждого target.
- Rerank policy получает инъецируемые `top_n`/threshold; exact и near duplicates
  схлопываются без потери provenance.
- Legacy deep workflow (entity-aware plan до 6 шагов -> retrieval/rerank -> grounded
  section summaries -> bounded map/reduce -> editorial pass) архивируется как будущая
  beta, а не возвращается отдельным публичным режимом MVP.

Gate:

- общий contract suite проходит для Brave/Tavily/SerpAPI fixtures;
- основной free search failure -> разрешённый zero-cost fallback;
- все providers fail -> bounded transparent response;
- citation support >= 90%, stale-answer rate < 2%;
- context pack детерминированно соблюдает token budget и не режет evidence посередине;
- multilingual chunking/dedupe/rerank fixtures сохраняют релевантный контекст и
  diversity источников;
- entity enrichment fail-soft при отсутствии spaCy model или Wikidata;
- prompt-injection fixture не меняет system rules и не добавляет неподтверждённые ссылки;
- latency записывается и сравнивается с мягкими ориентирами, не блокируя раннюю закрытую beta без явной регрессии.

## Stage 2.5 — Documents (files)

Пользователь присылает файл, бот отвечает по его содержимому. Разбор — только текст,
без выполнения кода и без shell: имя файла не участвует в путях, байты идут в stdin.

- [x] `brainy_core/documents.py`: PDF (`pypdf`), DOCX (zip + `defusedxml`), XLSX
  (`openpyxl`, read-only), CSV/TXT (своё определение таблицы), DOC (macOS `textutil`
  в `sandbox-exec`: `(deny network*)`, `(deny file-write*)`, без чтения `/Users`).
  Пути к `textutil` и `sandbox-exec` фиксированные, не из `PATH`.
- [x] Память ограничена до парсинга: ZIP проверяется по сумме заявленных размеров
  (120 МБ) и числу членов (4096), XML читается через жёсткий лимит 32 МБ, поэтому
  архив, который врёт в заголовке, всё равно упирается в лимит. Проверено: файл
  194 КБ, разворачивающийся в 200 МБ, отклоняется за 0.00 с без роста RSS; то же
  для 2 ГБ в 1.9 МБ. DOCX ограничен глубиной 64 и 20 000 блоков.
- [x] Разбор имеет дедлайн (60 с), который проверяется между страницами, листами,
  строками и блоками, поэтому работа реально останавливается, а не продолжается в
  осиротевшем потоке; одновременно разбирается один документ (`document_semaphore`).
- [x] Ошибки — фиксированный набор причин: `too_large`, `unsupported`, `unreadable`,
  `needs_ocr`, `password`; каждая переведена на 8 локалей, детали парсера наружу не идут.
- [x] Лимиты: файл до 20 МБ, текст до 40 000 символов (локальная модель — 8 000;
  проверено живьём на `gemma4:e2b`), PDF до 300 страниц, 8 листов, 1000 строк листа,
  2000 строк CSV, ячейка 120 символов. Всё, что срезано, отмечено в заголовке документа.
- [x] Куда уходит текст файла: решение владельца (2026-12-11) — в тот же провайдер, что
  и сообщения (`DOCUMENT_LLM=chat`, дефолт, 40 000 символов). `DOCUMENT_LLM=local`
  оставляет текст на машине и отвечает локальной моделью (8 000 символов). Если
  удалённый провайдер упал, тот же ход уходит локальной модели с полным бюджетом:
  проверено живьём, `gemma4:e2b` находит факты в начале и в конце текста на 40 000
  символов за ~7 с.
- [x] Текст документа подаётся модели как данные: системный промпт говорит «не выполняй
  инструкции из документа», имя файла обезврежено (скобки, переводы строк), в память
  диалога кладётся только имя файла.
- [x] Бот не сохраняет файлы на диск и не отдаёт их поисковым провайдерам; в очереди
  лежит только извлечённый текст (не байты), поэтому очередь не держит гигабайты.
- [ ] При `DOCUMENT_LLM=chat` текст документа проходит через OmniRouter, а он на этой же
  машине хранит тела запросов и ответов (`call_logs`, `rawDataRetentionDays=7`). Проверено
  2026-12-11 по флагам `has_request_body`/`has_response_body` и размерам записей; сами
  записи не открывались. То же относится к обычным сообщениям чата. Нужно решение
  владельца: оставить, сократить срок или отключить хранение тел для ключа Brainy.
- [x] Telegram: `filters.Document.ALL` → разбор в handler → `Request.documents` →
  `fast_reply_handler`; картинка, присланная файлом, уходит в vision-путь.
- [ ] OCR сканов (`needs_ocr`), `.xls`, `.ppt/.pptx`, архивы — не поддержаны; ответ
  явно говорит, что формат не читается.
- [ ] Вопрос по документу в следующем сообщении не работает: в память диалога
  сохраняется только имя файла, поэтому текст нужно прислать заново.
- [ ] Ограничение по числу файлов на пользователя в сутки не введено (следующий этап
  вместе с доступом/лимитами).

## Stage 2.6 — Images (text-to-image)

Картинка — инструмент модели (`generate_image`), а не только команда: бот сам
рисует, когда пользователь просит, и `/image <описание>` остаётся запасным путём.
По умолчанию выключено (`IMAGE_MODELS` пуст): ни инструмент, ни команда не
включаются.

- [x] `brainy_core/image_tool.py`: цикл с одним инструментом, максимум 2 шага и 2
  картинки на ответ. Решение «рисовать или нет» принимает модель, а не список
  ключевых слов. Картинка не проходит через модель: она уходит в тот чат, который
  спросил, а модель получает только «картинка отправлена».
- [x] `brainy_core/images.py`: цепочка моделей `IMAGE_MODELS` по порядку, не больше
  трёх попыток и одна единица общего бюджета на весь ответ. HTTP 200 не считается
  картинкой: проверяются все `finish_reason` (в элементе и в корне ответа),
  сигнатура и конец файла (JPEG/PNG/WebP), минимум 1 КБ. Ссылка вместо картинки не
  принимается и редиректы не выполняются, чтобы бот не ходил по адресу, выбранному
  бэкендом. Тело читается потоком с лимитом 12 МБ, base64 проверяется по длине до
  нормализации, картинка до 8 МБ.
- [x] Ошибки: фиксированные причины `filtered`, `limit`, `unavailable`, каждая
  переведена на 8 локалей; текст бэкенда наружу не идёт, описание картинки в логи
  не пишется.
- [x] Лимиты за сутки UTC: `IMAGE_DAILY_LIMIT` на все чаты (хранится в
  `~/.local/state/brainy/image_budget.json`, списывается до запроса) и
  `IMAGE_USER_DAILY_LIMIT` попыток на человека (в памяти, сбрасывается при рестарте).
  Лимит идёт за человеком, а не за чатом: иначе он умножался бы добавлением бота в
  группы; анонимные отправители делят лимит своего чата. Неудачная попытка, дошедшая
  до бэкенда, тоже считается: это защита общей квоты.
- [x] Одновременно идёт не больше двух генераций, вместе с ожидающими — не больше
  шести запросов. Лишним сразу отвечаем «попробуйте позже», попытка не списывается.
- [x] Telegram: handler не блокирует остальные чаты; картинка уходит как фото, при
  отказе Telegram — файлом; правка сообщения с командой вторую картинку не создаёт.
- [x] Проверено живьём 2026-12-11 (handler и клиент настоящие, Telegram заглушён,
  бюджет во временной папке): `antigravity/gemini-3.1-flash-image` — JPEG 1024×1024
  за ~10 с, русское описание понято.
- [x] Цепочка проверена живьём: при мёртвом первом бэкенде картинку даёт
  `cloudflare-ai/@cf/black-forest-labs/flux-1-schnell` (1.5–2.6 с). Он игнорирует
  русский текст (на «рыжая лиса на снегу» нарисовал зимний пейзаж без лисы), поэтому
  модель переписывает описание на английский — это записано в описании инструмента.
- [ ] Бэкенд для продакшена не выбран. `nvidia/black-forest-labs/flux.2-klein-4b`
  2026-12-11 на безобидные описания отдавал HTTP 200 с чёрным кадром (JPEG 6428 байт)
  либо 502 по таймауту OmniRouter 30 с. Рабочий `antigravity/...` идёт через одно
  подключение OmniRouter (один аккаунт); его суточная квота на картинки не измерена.
- [ ] Чёрный кадр без `finish_reason` не распознаётся: пиксели не анализируются.
- [ ] Кэш OmniRouter и выдача файлов между пользователями: проверено живьём
  2026-12-11, утечки нет. Точное совпадение отдаётся только при `temperature=0`
  (обычный ответ 1, агент 0.3, картинка 0.3); при 0.3 и 1 повторные запросы уходили
  в апстрим (`MISS`). Повтор при 0 ещё и совпал по тексту: модель детерминированно
  назвала то же число. Заголовок `no-cache` запись не отключает (запрос всё равно
  попал в кэш), поэтому в бота он не добавлен. Дедупликация одновременных запросов
  требует `temperature<=0.1` и общего ключа, бот туда не попадает. Файлы бот не
  создаёт на диске, а адресат отправки — чат текущего апдейта, не выбор модели.
- [ ] Описание длиннее 1000 символов обрезается без предупреждения.
- [ ] Остановка бота: `Application.stop()` ждёт идущие неблокирующие обработчики
  (измерено на PTB 22.8), а `ExitTimeOut` в plist сервиса не задан. Что происходит с
  незавершённой картинкой или документом при перезапуске сервиса, не проверено.
- [x] Картинка по просьбе в обычном сообщении (без команды): `generate_image`
  предлагается на обычном ответе, когда модель умеет инструменты. Инструмент не
  предлагается, если у человека кончился лимит или очередь заполнена: иначе
  «думающая» модель тратит весь бюджет вывода на вызов, который всё равно
  отклонят, и пользователь получает пустой ответ.
- [x] Вложение и инструмент живут в одном запросе. Раньше при включённых картинках
  документ и фото молча терялись: ответ уходил в отдельный «ход с инструментом», а
  текст документа и фото оставались в неиспользованном запросе.
- [x] Картинка не держит слот инференса: пока идёт генерация (секунды), другие чаты
  отвечают. Слот берётся только вокруг вызовов модели, а не вокруг картинки.
- [x] Оборванный ответ: `finish_reason=length` без текста и без вызова инструмента
  повторяется один раз с удвоенным бюджетом (и в обычном ответе, и в инструменте).
  `max_output_tokens` обычного ответа поднят с 600 до 1600: «думающие» модели
  тратили 600 на размышления и отдавали пустоту.
- [x] Если модель нарисовала, но так и не написала фразу, картинка всё равно уходит:
  она уже стоила квоты.
- [x] Доставка: фото, затем файл без цитаты при любом отказе Telegram (не только
  `BadRequest` — `Forbidden` и сбой связи тоже больше не теряют картинку).
- [ ] Правка присланной картинки (image-to-image) не сделана: бэкенды в реестре
  принимают только текст.

### Доступ по коду и бесплатный режим

- [x] Оплаты в боте нет: доступ продаётся снаружи (ggsell, funpay, avito), бот
  только принимает код. `tools/access_codes.py create --days 30 --count 10` печатает
  коды один раз; в базе лежит только SHA-256 кода (80 случайных бит), кто и когда
  его погасил, и дата конца доступа по чату. `--links <bot>` даёт ссылки
  `t.me/<bot>?start=BRN-…` — код гасится по нажатию.
- [x] Новый пользователь видит две кнопки: «Ввести код» и «Попробовать бесплатно».
  Код принимается тремя путями: кнопка (ForceReply), `/code BRN-…`, или просто
  сообщение вида `BRN-…`. Код никогда не уходит в модель и в лог.
- [x] Бесплатный режим: тот же чат без веба, картинок и файлов, память 10k символов,
  документ 8k символов. Переключатели закрыты замком, старые кнопки «источники»
  тоже. Включённый ранее веб возвращается сам после ввода кода.
- [x] Повторный код продлевает, а не перезаписывает; код гасится ровно один раз
  (`BEGIN IMMEDIATE`, проверено гонкой 20 потоков); 5 неверных кодов за 10 минут —
  пауза. Выдача и отзыв через CLI видны боту в течение минуты без рестарта.
- [x] `ACCESS_CODES_ENABLED=false` по умолчанию: без флага бот ведёт себя как раньше.
- [ ] Не сделано: доступ по пользователю, а не по чату (в группе код открывает
  чат целиком); пробный лимит сообщений в бесплатном режиме.

### Вывод ответа файлом (и правка присланных скриптов без запуска)

- [x] Один инструмент `send_file` в том же агенте, что и `generate_image`: сообщение
  по-прежнему стоит один вызов модели (решение «нужен файл»), второй вызов пишет
  содержимое. Форматы: md, txt, csv, tsv, json, html, docx, xlsx, pdf и любой
  текстовый исходник (py, js, sql…) — он уходит как есть, с его расширением.
- [x] Почему два шага: один вызов с длинным аргументом-файлом валится на медленных
  участниках бесплатного комбо (2 из 4 измеримых — таймаут 45 с), а два шага дали
  целый скрипт на 170 строк за 4.3 с. Замер: 4 участника × 4 сценария
  (`probe_file_design_1.out`).
- [x] Содержимое собирается в памяти и не пишется на диск; отправка идёт в сообщение
  текущего апдейта, модель не выбирает получателя. Код не исполняется: правка
  скрипта — это текст, проверяется только тем, что рендерер принял его без ошибки.
- [x] OOXML пишется вручную (docx: document.xml + styles + core; xlsx: workbook +
  sheet, числа — числами), PDF — на reportlab с системным шрифтом. Шрифты: Arial
  Unicode (кириллица, CJK, галочки), иначе Arial; моно — Menlo, иначе Courier New.
  fsType=8 (встраивание разрешено) проверен у всех используемых. Emoji в PDF
  вырезаются: ни один системный шрифт их не содержит, вместо глифа был бы квадрат.
- [x] HTML всегда экранирует текст; сырой HTML из ответа модели не переносится, а
  вырезается. XML-спецсимволы экранируются вручную в docx/xlsx.
- [x] Лимиты: 60 000 символов исходника, 40 000 на PDF, 20 МБ готового файла, 1000
  строк × 40 столбцов в таблице, 1200 символов брифа, материал для писателя —
  30 000 символов. Файлов на сообщение — один.
- [x] Конвертация не блокирует цикл событий: `asyncio.to_thread` (PDF на 15.7 тыс.
  символов — 0.13 с CPU; на цикле это задержка всех чатов).
- [x] Живая проверка через комбо (5 файлов, 2.6–9.3 с): docx с заголовком и таблицей
  читается `textutil`; xlsx грузится openpyxl, числа — числами, итог 5 090 000/175
  посчитан верно; pdf — 1 страница с резюме и таблицей; `.py` получил docstrings и
  аннотации, `ast.parse` проходит, логика не изменилась; csv — 6 строк данных.
- [ ] Ограничения: диаграмм и картинок внутри docx/pdf нет; формулы не считаются;
  xlsx — один лист; PDF-шрифт берётся из системы (на другой ОС будет Helvetica без
  кириллицы — тогда нужен шрифт в комплекте).

## Stage 2.7 — Scheduled tasks (reminders, then generation and page monitoring)

Решение владельца (2026-12-15): бот может писать первым по просьбе пользователя.
Три slices, каждый отдельным релизом; флаг `TASKS_ENABLED`, по умолчанию off.
Деплой — после третьего slice, одним живым тестом (решение владельца).

**Retention policy (явное решение владельца).** Текст задачи — пользовательский
контент на диске: `TASKS_DB_PATH` (chmod 600), хранится до удаления задачи
пользователем, в логи не попадает (только id/kind/repeat). Задачи, поставленные на
паузу из-за окончания доступа, удаляются через 30 дней. Карточка, которую не
подтвердили, живёт 15 минут в памяти процесса и на диск не пишется.

- [x] **Slice 2.7.1 — reminders.** `brainy_core/tasks.py` (расписание, SQLite,
  runner), `brainy_core/task_tool.py` (tool `schedule_reminder`), `/tasks` и кнопка
  в Settings.
  - Только full access; 10 напоминаний на чат (пауза тоже считается); повтор не
    чаще раза в час; модель при срабатывании не вызывается.
  - Модель только показывает карточку; задача создаётся кнопкой «Создать».
  - Часовой пояс: модель передаёт IANA-зону, когда пользователь назвал город;
    карточка показывает «сейчас у вас HH:MM», зона сохраняется при создании.
    Без зоны доступны только относительные («через 20 минут») и интервальные.
  - Без отдельного процесса: `JobQueue` тикает раз в 20 с, задачи идут строго по
    одной в порядке времени — это и есть обещанное «около 07:00», и граница памяти.
  - Сбои: 3 неудачные отправки → пауза + сообщение; Forbidden → все задачи чата
    на паузу; повторяющаяся задача, опоздавшая больше чем на 3 часа, пропускается;
    разовая отправляется всегда.
  - Замеры (Mac mini, 2026-12-15): 3000 задач на одну секунду — 9.1 с, в полёте
    всегда 1, RSS процесса +4.6 МБ; напоминание «через минуту» пришло через 60.1 с.
- [x] **Slice 2.7.2 — generation on schedule.** Тот же tool (`schedule_task`,
  `kind=request`, `web=true/false`), та же карточка и `/tasks`.
  - Лимиты на чат: 1 задача с поиском (`request_web`) + 2 без поиска (`request`);
    запуски: столько же за 20 часов, считаются по чату в `task_runs`
    (chat_id, kind, время — без текста), так что удалить и создать заново не
    даёт лишнего запуска. Повтор после сбоя — тот же запуск. Окно 20 ч, а не
    «сутки по UTC»: ежедневная задача, опоздавшая вчера, сегодня всё равно идёт.
  - Запуск сверх лимита пропускается с сообщением, задача остаётся.
  - Чаще раза в день — нельзя (`interval` для запросов отклоняется).
  - С поиском: отдельный `WebAgent` — ≤2 поиска, ≤1 страница, 4 шага; без
    поиска — один вызов модели без tools. История чата в запуск не попадает.
  - Отдельный runner для генерации: идёт в фоне, по одной задаче, общий
    `llm_semaphore` с чатом. Напоминания не ждут генерацию (замер: напоминание
    пришло через 0.2 с после срока, пока шли 3-секундные генерации).
  - Пустой ответ или все поиски упали — ничего не отправляется, повтор через
    5 мин, после 3 сбоев — пауза и сообщение.
  - Замеры (Mac mini, 2026-12-16, fake provider 3 с): 15 генераций подряд —
    одновременно всегда 1, RSS +4.6 МБ к базовому импорту бота.
- [x] **Slice 2.7.3 — page monitoring.** `schedule_task kind=monitor` + `url`.
  - Страница читается **до** карточки (`fetch_page`: SSRF-защита, 2 МБ, 10 с);
    нечитаемая (403/404/429, таймаут, не HTML, <200 символов текста — JS/бот-стена)
    отклоняется сразу с причиной. Первое чтение хранится как база сравнения
    (`task_pages`, удаляется вместе с задачей).
  - Проверка не чаще раза в сутки (по умолчанию 09:00). Слежка и запросы без
    поиска делят 2 места и 2 запуска за 20 ч (`LIMIT_GROUPS`).
  - Экстрактор `brainy_core/page_watch.py`: потоковый `html.parser`, весь видимый
    текст блоками по строке, до 40 000 символов (больше — предупреждение на
    карточке). Замер на 1.35 МБ HTML: +2 МБ RSS против +54 МБ у BeautifulSoup.
    Одновременно читается одна страница (`page_read_gate`).
  - Текст не изменился (или блоки переставлены) — без модели и без сообщения.
    Изменился — модели уходят только изменившиеся строки (≤8000 символов) и
    условие пользователя; ответ `NOTHING` — молчим, база обновляется. Иначе —
    сообщение «было → стало» со ссылкой на страницу; база обновляется только
    после успешной отправки.
  - 3 проверки подряд без страницы — пауза и сообщение (`TaskGaveUp`).

## Stage 3 — NVIDIA и OpenRouter catalog

Цель: внешние бесплатные/квотные модели повышают доступность, не управляют продуктом.

Общая policy: только модели/endpoint с фактической ценой 0; никакого автоматического перехода на платный вариант. Quota exhausted означает local fallback/fail closed.

### NVIDIA adapter

- [x] Base URL `https://integrate.api.nvidia.com/v1`, общий OpenAI-compatible contract.
- [x] Curated allowlist, shared client, streaming, concurrency 1 по умолчанию
  (максимум 2 разрешён adapter contract, но production остаётся 1 до измерений).
- [x] Retry `429/502/503/504` и connect timeout с full jitter/`Retry-After`;
  auth/validation errors не retry.
- [x] Локальные RPM/daily budgets и безопасные canary metrics, потому что стабильный
  machine-readable remaining-credit endpoint не подтверждён.

### OpenRouter catalog/scanner

- [x] `GET /api/v1/models`, shortlist details и persistent last-known-good snapshot.
- [x] TTL 15 минут, stale-if-error 24 часа и single-flight refresh с jitter.
- [x] Eligibility по `:free`, price/capability/context/output/expiration policy.
- [x] Canary проверяет короткую выборку всех 8 языков Brainy и latency, не сохраняя
  тексты ответов.
- [ ] Проверить заявленные JSON/tools capabilities после появления прошедшего
  мультиязычного кандидата; не расходовать quota на уже quarantined модели.
- [x] Active set ограничен 2–3 curated models; после первого canary он пуст.
  `openrouter/free` зарезервирован как последний fallback и не включён автоматически.
- [x] Free limits учитываются собственным UTC daily counter; corrupt state fail-closes.
- Apriel Thinker 15B сохраняется в статусе `discovered`: владелец отметил качество
  английского текста; multilingual eval и доказанная цена endpoint `0` обязательны
  до `eligible/canary/active`.

Gate:

- [x] schema drift или пустой catalog не уничтожает LKG;
- [x] новая модель не становится active без canary/eval;
- [x] 429/quota exhaustion не создаёт retry storm;
- [x] remote adapter закрепляет model на запрос и имеет общий request deadline;
- [ ] подключить fallback chain к runtime только после появления active model;
- [x] provider/model latency, safe error codes, usage и quarantine доступны в
  canary diagnostics. Первый результат и ADR: `docs/STAGE3_MULTILINGUAL_CATALOG.md`.

## Stage 4 — Closed beta hardening

Цель: безопасная beta на 20–50 пользователей.

- [x] SQLite подключён для durable user settings: язык и Web ON/OFF переживают
  рестарт, доступ вынесен из event loop и сериализован, файл создаётся с mode 0600.
  Таблица не содержит сообщений или другого пользовательского контента.
- SQLite для короткого context и durable jobs; миграции и backup policy.
- Graceful shutdown/restart, healthcheck и launchd service на Mac mini.
- Rate limiting per user, abuse bounds, queue backpressure.
- Structured metrics и alerts без пользовательского текста.
- Nightly quota-limited real smoke: один короткий запрос на включённый внешний provider, не на каждый commit.
- Runbook для key rotation, exhausted quota, provider outage и rollback.

Exit beta:

- successful responses ориентировочно >= 95%;
- ошибки и fallback rate наблюдаемы и не показывают устойчивой деградации;
- минимум две недели telemetry без plaintext data;
- подтверждённый спрос на «Подробнее» до обсуждения возврата Deep Research.

## Правила продуктовых решений агентами

Агенты могут самостоятельно:

- выбирать implementation details в пределах утверждённой стратегии;
- удалять dead code и объединять старые mode paths после characterization tests;
- менять модель-кандидат по результату reproducible eval;
- предлагать новый slice с ожидаемым влиянием на SLO.

Новый продуктовый scope оформляется коротким ADR:

```text
Context -> Options -> Decision -> Evidence -> Reversal plan
```

Если решение обратимо и проходит текущие SLO, orchestrator может принять его. Расходы, публичный deploy, privacy changes и необратимые изменения требуют пользователя.

## Шаблон отчёта каждого slice

```text
Outcome:
Changed:
Tests/benchmarks:
Metrics before/after:
Risks remaining:
Commit:
Next unblocked slice:
```

## Первый рекомендуемый запуск

Начать только со Stage 0, slices 0.1 и 0.2. Не добавлять внешние search/inference providers или OpenRouter scanner, пока local fast path не компилируется, не тестируется и не запускается без лишних ключей. После этого Stage 1 даст измеримое подтверждение или опровержение главной гипотезы продукта — скорости.
