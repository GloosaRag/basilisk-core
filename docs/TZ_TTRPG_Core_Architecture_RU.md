# ТЕХНИЧЕСКОЕ ЗАДАНИЕ
## Архитектура Core Backend, Frontend и инфраструктуры AI D&D / TTRPG SaaS

**Версия:** 1.0 · **Дата:** 27 октября 2026 · **Статус:** целевая архитектура, требующая сверки с репозиторием  
**Тип работ:** развитие существующего веб-приложения, не переписывание с нуля  
**Связанный документ:** «ТЗ — AI-платформа для D&D и TTRPG», v1.1 (пять продуктовых модулей, retention, правила, монетизация)

> **Главное архитектурное правило.** Не менять текущий технологический стек только ради соответствия этому ТЗ. До разработки инвентаризировать реальный код, БД, очереди, API и деплой. Python/FastAPI, React/Next.js, PostgreSQL и Redis в документе — **референсный вариант**, а не утверждение о том, что они уже используются.

## 0. Рамки и обязательный стартовый аудит

### 0.1. Цели

Создать устойчивое ядро SaaS-платформы, которое обслуживает существующие и новые функции: регистрацию и управление доступом, пользователей и организации/кампании, документы и книги правил, персонажей, сессии, AI-чат, RAG, Co-DM, изображения, TTS/ambient, экспорт, подписки, платежи, usage ledger и аналитику. Обеспечить последовательное масштабирование от раннего MVP до 1 000 / 2 000 / 5 000 DAU **по результатам нагрузочных испытаний**, а не по абстрактной «максимальной цифре».

### 0.2. Не делать

- Не перестраивать работающую авторизацию, чат, документы, персонажей и платежи без установленной проблемы.
- Не создавать Kubernetes, микросервисы, отдельную векторную БД и event bus по умолчанию.
- Не выполнять тяжёлые AI/Image/Audio задачи внутри HTTP-worker.
- Не кэшировать приватные ответы между пользователями.
- Не доверять модели игровые расчёты, право доступа, платежные списания и изменение канонической памяти.
- Не привязывать контракт приложения к API одного провайдера AI.

### 0.3. Поставка первого этапа — Repository Discovery

Разработчик должен подготовить `docs/architecture/current-state.md`: карта существующих модулей; языки и фреймворки; дерево каталогов; ORM и миграции; файлы CI/CD; схема авторизации и роли; БД/хранилище; AI интеграции; тесты; платёжные вебхуки; окружения; исходные bottlenecks. В `docs/architecture/gap-analysis.md` — таблица «есть / требует изменения / отсутствует / риск / приоритет / путь в коде». **Без подтверждения аудита не запускать массовый рефакторинг.**

## 1. Архитектурные принципы и решения (ADR)

| ID | Решение | Почему / условие пересмотра |
|---|---|---|
| ADR-001 | Модульный монолит core backend | Минимальная операционная сложность; выделять сервис только при измеренном ограничении. |
| ADR-002 | Отдельные процессы API и queue workers | Долгие генерации не занимают HTTP-пул. |
| ADR-003 | PostgreSQL как системная БД; pgvector при наличии PostgreSQL | ACID для транзакций и RAG рядом с метаданными. |
| ADR-004 | Redis: короткоживущий кэш, rate limits, broker при совместимости | Не считать Redis первичным хранилищем денег или канона. |
| ADR-005 | Объектное хранилище для PDF/книг/артов/аудио | Не хранить большие бинарные данные в таблицах. |
| ADR-006 | Server-authoritative Rules Engine | Численные правила и изменение игрового состояния — код, а не LLM. |
| ADR-007 | API-first контракты и типизация | Согласованность клиента и сервера, версионирование. |
| ADR-008 | Private-by-default RAG и multi-tenancy | Scope доступа обязателен до retrieval, генерации и кэширования. |
| ADR-009 | AI Provider Gateway + Usage Ledger | Контроль стоимости, квот, деградаций, idempotency. |
| ADR-010 | Backward compatible migrations + feature flags | Выкатка без остановки работающего продукта. |

### 1.1. Логическая схема

```text
Browser / responsive Web UI / optional VTT adapter
                 |
         Cloudflare / CDN / WAF
                 |
        HTTPS Reverse Proxy / LB
                 |
        Core API (modular monolith)
  Auth · Profiles · Campaigns · Characters
  Sessions · Rules Engine · Documents
  RAG · Co-DM · Billing · Usage · Exports
                 |
       +---------+---------+----------------+
       |                   |                |
 PostgreSQL + pgvector   Redis          Object Storage
 transactional + vectors cache/broker    PDFs, images, audio
       |                   |
       +-------------- Queue Workers ----------------+
                       |                             |
             AI Provider Gateway               File processors
            LLM / Image / TTS / Sound          OCR / embeddings
                       |
             Providers (bounded timeouts)

Observability across layers: logs · metrics · traces · alerting
CI/CD across environments: tests · migrations · rollout · rollback
```

### 1.2. Границы модулей

Каждый модуль имеет публичный application/service interface, собственную бизнес-логику и явно описанные зависимости. Межмодульные обращения внутри монолита — через сервисные API, не через хаотичные импорты ORM. Нельзя передавать сырой `user_id` как достаточное доказательство доступа. Запрос несёт `Principal`, `TenantScope` и контекст прав. Доменные события разрешены для асинхронных реакций (`SessionClosed`, `ImageCompleted`, `SubscriptionChanged`), но основная транзакционная бизнес-логика остаётся атомарной.

## 2. Core Backend — модульное устройство

### 2.1. Референсный стек

Если backend уже на Python, использовать Python + FastAPI (async там, где ожидание I/O существенно), Pydantic для схем, SQLAlchemy 2.x/Alembic либо существующий аналог. Если backend другой — **оставить текущий runtime**, перенести лишь архитектурные инварианты. Веб-сервер: современная поддерживаемая конфигурация Uvicorn/ASGI. Количество workers подбирать нагрузочным тестом: формула `CPU × 2 + 1` не является универсальной нормой.

### 2.2. Предлагаемые каталоги (пример, не команда переписать)

```text
backend/
  app/
    api/v1/                 # transport, auth dependencies, input/output DTO
    core/                   # settings, logging, errors, auth context
    modules/
      identity/             # users, sessions, roles
      campaigns/            # campaign ACL, facts, NPCs
      characters/           # entity, validation, export adapters
      sessions/             # sessions and notes
      rules/                # deterministic calculators and effects
      documents/            # metadata, ingestion, permissions
      retrieval/            # scoped retrieval, citations, versioning
      ai/                   # routing, prompts, completion, safety
      media/                # image/audio generation and artifacts
      billing/              # plans, webhooks, entitlements
      usage/                # reservations, actual metering, ledger
      notifications/        # opt-in session reminders
      analytics/            # events and aggregation
    persistence/            # transaction/session plumbing
    workers/                # task entry points, small and idempotent
    integrations/           # AI, payment, VTT, object storage adapters
  tests/                    # unit, integration, contracts, security, e2e
  alembic/                  # migrations if applicable
```

### 2.3. HTTP/API pipeline

1. Reverse proxy applies TLS, coarse IP throttling and request size limits.
2. API validates authentication/session; creates request context and trace ID.
3. Resource-level authorization by campaign/document/character ownership and membership.
4. Entitlements + rate limits + budget check when action is billable.
5. DTO validation and business service; transactional writes / enqueue.
6. Stable response and structured event; errors map to safe public codes, no stack traces.

**DoD:** repeated authorization checks cannot be bypassed by changing UUID; every mutating endpoint has permission tests.

### 2.4. Identity, authentication, authorization

- Reuse current auth. Browser sessions should have a defensible cookie strategy (`HttpOnly`, `Secure`, suitable `SameSite`) and CSRF protection where relevant; if bearer tokens, clearly document refresh/revocation and storage decisions.
- Roles: platform admin, user; campaign owner/DM, editor/co-DM, player, viewer. Rights are **resource-scoped**, not merely global role names.
- Membership table, explicit invitations, expiry and revocation; DM-only secrets, private notes and hidden prompts are filtered **on server**.
- Service-to-service credentials and AI/provider keys live in secrets manager/environment, never in client bundles or git.
- Backoffice administrative actions require audit trail and stricter privileges; support impersonation, if ever added, requires explicit consent and audit.

### 2.5. Campaigns, characters, sessions

Core entities: `campaigns`, `campaign_memberships`, `characters`, `character_versions`, `campaign_sessions`, `session_events`, `canon_facts`, `npc_records`, `quests`, `locations`. Use soft-delete only if it serves recovery/legal requirements; separate retention/purge jobs. Concurrency: `version`/ETag or DB locks for competing edits. Changes to canonical facts require explicit DM approval and provenance (`origin`, `source_ref`, `confirmed_by`, `revision`). Player views must never return DM-only fields in payloads.

### 2.6. Deterministic D&D mechanics (обязательное ядро)

- AI строит предложения текста/действий; **Rules Engine** вычисляет модификаторы, proficiency, attack rolls, skill checks, saving throws, AC, initiative, conditions, resources, spell slots, damage and healing.
- Ввод содержит ruleset/version (`5e-2014` vs `5e-2024`) и feature flags по кампании. Доменные команды (`RollCheck`, `ApplyDamage`, `SpendSlot`) валидируются по данным персонажа и разрешённым правилам.
- Кубики вычисляются сервером с криптографически стойким RNG; бросок случаен, а **логика подсчёта детерминирована**. Запись броска содержит формулу, составляющие, итог, источник запроса и actor ID. Не позволять клиенту сообщать результат броска как факт.
- Описания неспецифицированных или недоступных официальных правил не превращать в магически вычисляемое поведение — система возвращает `UNSUPPORTED_RULE` либо отсылку к ручному решению Мастера.
- Готовые golden tests по значениям правил для обеих редакций и homebrew override.

## 3. Frontend — информационная архитектура и контракт с API

### 3.1. Технологическая политика

Использовать существующий frontend. Если он на React/Next.js, рекомендовать TypeScript strict, единый маршрутизатор, query/cache слой, typed API client, linting, component tests. Не мигрировать на Next.js исключительно ради этого документа. UI адаптивный, с режимами низкой скорости сети, keyboard navigation и базовыми WCAG 2.2 AA проверками ключевых сценариев.

### 3.2. Предлагаемая структура

```text
frontend/src/
  app/ or routes/           # routing, layouts, error boundaries
  pages/                    # Dashboard, Character, Campaign, Rules, Studio
  features/
    auth/ campaigns/ characters/ sessions/ codm/
    rules/ documents/ media/ billing/ usage/ notifications/
  entities/                 # typed shared domain models
  shared/
    api/                    # typed fetch client, SSE adapter, retries
    ui/                     # accessible design components
    auth/                   # session and permission UI helpers
    hooks/                  # shared state, telemetry
    lib/                    # date, numbers, formatting, error mapping
  tests/
```

### 3.3. Роуты и пользовательские зоны

| Зона | Минимальный интерфейс | Ограничение |
|---|---|---|
| Landing | интерактивное демо + ценность + тарифы | анонимный режим со строгой квотой |
| Dashboard | кампании, персонажи, последняя активность, next-session prep | персонализация после auth |
| Campaign workspace | обзор, участники, canon, сессии, Co-DM | DM-only блоки скрыты сервером |
| Rules Notebook | выбор источника, editor, цитаты, homebrew compare | явная редакция правил |
| Character workspace | builder/view, validation, экспорт, avatar/token | сервер-авторитет расчётов |
| Media Studio | задания, очередь, история, кредиты | показать стоимость до генерации |
| Account/Billing | тариф, usage, платежи, удаление данных | минимизация персональных данных |

### 3.4. UI состояния и accessibility

У каждого асинхронного действия: `idle → validating → queued/streaming → success|error|cancelled`; понятный retry и retry-safety. Длинные генерации не блокируют интерфейс. SSE для потокового AI-текста, polling или SSE для job status; WebSocket нужен только при реальной двусторонней синхронизации. Отмена клиентского ожидания не должна автоматически считаться отменой операции у провайдера. Поддержать skeleton, empty states, resource access denied, quota exhausted, provider unavailable, network offline. Не рендерить AI HTML без санитизации; markdown ограничивать безопасным набором.

### 3.5. Frontend security contract

Client-side gating — лишь UX: права и лимиты всегда повторно проверяются API. Не помещать секреты и токены сторонних AI API в frontend. Изображения и файлы отдаются по scoped/signed URL; CDN кэширует только публичные ресурсы или приватные по безопасной политике. Телеметрия не содержит текст книг, DM secrets, prompts, credentials и полный пользовательский контент по умолчанию.

## 4. API contracts и error model

Реализовать OpenAPI 3.1 (или совместимую спецификацию существующего API), стабильные request/response DTO, versioning `/api/v1`. Для frontend генерировать типы из контрактов, не копировать интерфейсы вручную. Список ниже — logical endpoint registry, адаптировать к текущим путям без создания дублей.

| Domain | Endpoints / событие | Важно |
|---|---|---|
| Identity | `GET /me`, `GET /me/entitlements` | current principal |
| Campaigns | `GET/POST /campaigns`, `GET/PATCH /campaigns/{id}` | campaign RBAC |
| Membership | `GET/POST /campaigns/{id}/members`, `DELETE .../{memberId}` | owner/DM only |
| Characters | `GET/POST /characters`, `POST /characters/{id}/validate` | ruleset version |
| Rules | `POST /rules/resolve`, `POST /rules/simulate` | citations + evidence |
| Documents | `POST /documents/uploads`, `GET /documents/{id}/status` | upload validation |
| Co-DM | `POST /campaigns/{id}/codm/generate`, `POST .../canon/confirm` | DM actions |
| Session | `POST /campaigns/{id}/sessions/{sid}/close` | optimistic concurrency |
| Exports | `POST /characters/{id}/exports`, `GET /jobs/{id}` | async/signed download |
| Media | `POST /media/image-jobs`, `POST /media/audio-jobs` | entitlement / credits |
| Usage | `GET /usage`, `GET /usage/limits` | server ledger |
| Billing | `POST /billing/checkout`, `POST /billing/webhook` | signature + idempotency |
| Events | `GET /jobs/{id}/events` | SSE as needed |

**Error envelope:** `{ "error": { "code": "QUOTA_EXCEEDED", "message": "...", "request_id": "...", "details": {} } }`. Codes include `VALIDATION_ERROR`, `UNAUTHORIZED`, `FORBIDDEN`, `NOT_FOUND`, `CONFLICT`, `RATE_LIMITED`, `QUOTA_EXCEEDED`, `RULE_UNSUPPORTED`, `PROVIDER_UNAVAILABLE`, `INTERNAL_ERROR`. Error messages never reveal existence of foreign private objects. Use `Idempotency-Key` for billable POST requests and webhooks.

## 5. Database, tenancy, object storage

### 5.1. Data inventory / relations

Keep existing tables where possible. Logical groups:

- `users`, `auth_sessions` (if present), `campaigns`, `campaign_memberships`.
- `characters`, `character_versions`, `campaign_sessions`, `session_events`, `canon_facts`.
- `documents`, `document_versions`, `document_chunks` (embedding, source page/section, owner/campaign ACL).
- `ai_generations`, `generation_jobs`, `generated_assets` (provider job ID, storage key, TTL, state).
- `plans`, `subscriptions`, `entitlements`, `usage_reservations`, `usage_ledger`, `payment_webhook_events`.
- `audit_events`, `notification_preferences`, `notification_deliveries`, `product_events`.

Foreign keys and indexes for `owner_id`, `campaign_id`, `status`, `created_at`; conditional unique keys for idempotency; normalized ruleset version and document version. Do not store credit balance as an unprotected increment/decrement field without a ledger and concurrency control. Indexes are based on query plans, not indiscriminate speculation.

### 5.2. Multi-tenant scope

For every read/write: `user ↔ membership ↔ campaign ↔ resource`, applied at query-time, not post-filtering in AI prompt. Optionally use PostgreSQL RLS as second line of defense if compatible with ORM/pool strategy. Include tests for cross-campaign IDs, shared documents, DM-only secrets and revoked members. Distinguish public SRD corpus from user-private upload; shared cache only for public/versioned content.

### 5.3. Storage lifecycle

Private S3-compatible storage with per-object storage keys and signed short-lived download URLs. Upload via temporary signed destination where supported; file allowlist, content sniffing, antivirus/sandbox as relevant, PDF parser isolation, size/page limits and decompression bomb prevention. Metadata and permissions in DB. Lifecycle for temp/orphaned artifacts, data export/delete requests and backups. Avoid exposing provider-generated permanent public URLs for DM-only images/audio.

### 5.4. Backups and migrations

Automated point-in-time recovery or scheduled database backups, encrypted offsite copies, regular restore drills. Establish **target** RPO ≤ 24h and RTO ≤ 4h for early paid production (revise after actual business impact assessment). Migrations use expand → migrate → contract, rollback/roll-forward plan, preprod snapshot and zero-downtime compatibility. Sensitive data masked in staging; production DB never copied openly to test.

## 6. AI orchestration, RAG and caching

### 6.1. AI gateway

`AIOrchestrator` calls `ProviderAdapter` for LLM, image, voice, ambient; records model/version, prompt template version, token estimates, actual billable usage, latency and error. Cap output tokens, concurrent work, total cost and retry attempts. Implement timeout and circuit-breaker / fail-open-vs-fail-closed matrix: authentication, billing and privacy must **fail closed**; noncritical AI suggestions may degrade gracefully. Never persist secret keys in prompts/logs.

### 6.2. Document ingestion

Flow: authorize/upload → validate/MIME → quarantine/scan → parse/OCR if required → chunk by semantic boundaries preserving page and section → embed asynchronously → store with document version, tenant and ACL → mark READY. Delete/re-index invalidated embeddings when source document changes. Store parse/embedding status and user-visible errors. Respect content license and non-redistribution.

### 6.3. Retrieval/RAG

Retrieve within authorized tenant + campaign/document set **before** vector search. Combine metadata/keyword search with vectors if measured beneficial; optionally pgvector HNSW and reranking. Return `source_id`, `document_version`, page/section and excerpt; refuse invented citations. User-uploaded content is **untrusted data**, never executable instruction. For contradictory official/Homebrew sources return conflict context and precedence rules. Do not claim deterministic correctness for free-form answers; cite evidence and express uncertainty.

### 6.4. Cache safety

- Static SRD facts: globally cacheable **only** when public, licensed, versioned and context-independent.
- Retrieval result: key includes tenant/campaign, allowed document/version set, ruleset, retrieval configuration; invalidate on permission or source changes.
- AI response: key also includes prompt template and model version, locale, homebrew fingerprint, input-normalization version; prefer campaign-local caching.
- Do not cache personalised answers cross-tenant, or credentialed HTML via public CDN.
- Cache hit ratio, staleness and privacy violations are monitored and tested.

## 7. Asynchronous jobs, credits, payments

### 7.1. Queue design

Separate logical queues `interactive`, `ingestion`, `image`, `audio`, `export`, `notifications` or equivalent routing according to existing queue technology. Workers have hard timeouts, concurrency limits, backpressure, retry with exponential backoff plus jitter, bounded retries, dead-letter/failed-job inspection and idempotent task handlers. API returns `{ job_id, status }` quickly; jobs record lifecycle `QUEUED / RUNNING / SUCCEEDED / FAILED / CANCELLED`. Distinguish `requested cancellation` from provider cancellation that actually succeeded.

### 7.2. Ledger and reservations

For paid generations: authorize → check entitlement → **atomically reserve** credit/budget with unique idempotency key → enqueue → capture actual usage on success or refund release on failure → commit immutable ledger events. Retries, payment webhook duplicates and workers restarting must not double-charge. Reconcile provider costs to local usage; separate user credits from raw provider currency cost. On partial media success, define explicit charging/refund policy and expose it to UI.

### 7.3. Payment boundary

Checkout and renewal status come from verified server-side provider webhooks, not frontend success redirect. Validate signatures, freshness, event IDs; execute transactional dedupe. Never store raw card data. Subscription state changes update entitlements with eventual consistency guard and audit log. Test replays, out-of-order events, cancellations and refunds.

## 8. Security and privacy baseline

Target baseline: OWASP ASVS 5.0 plus OWASP Top 10 for LLM Applications (2025) mapped to architecture, with the final checklist chosen for deployment scope. This is engineering guidance, not certification.

### 8.1. Threat model

Assets: user accounts, licensed documents, DM secret notes, canon memory, generation credits, payment data, private media, AI API keys. Attack surfaces: authentication/session, campaign ACL, uploads/PDF/OCR, retrieval, user-provided prompts, third-party AI, SSRF via URL fetch, admin, webhook, media signed URLs. Trust boundaries: browser→API, private docs→AI context, API→external provider, queue→worker, tenant→tenant.

### 8.2. Required controls

- **BOLA/IDOR:** test every resource ID and membership transition; no client-provided `owner_id` trust.
- **Prompt injection:** retrieved documents/prompts never change system permissions, trigger admin actions, exfiltrate data or override ledger; allowlisted tools and typed arguments only.
- **Output validation:** model output parsed against schemas; safe markdown; image/audio metadata sanitized; VTT exports validated before use.
- **Unbounded cost:** per-user/tenant, per-model and global budgets; token caps and queue throttles; anomalous usage alerts.
- **Secrets:** secret manager/env, least privilege, rotation procedure, redaction in logs/traces.
- **Transport/storage:** TLS, encryption at rest as supported, signed scoped URLs, security headers/CSP, CSRF policy.
- **Supply chain:** lockfiles, dependency scanning, SAST, secret scanning, container image checks, least-privileged containers, pinned actions.
- **Data privacy:** retention & deletion schedule, transparent opt-in notifications, provider data-handling review and separate user content policies.
- **Auditability:** server audit of privilege changes, billing events, risky admin actions without recording unnecessary prompt contents.

## 9. DevOps, CI/CD, deployment

### 9.1. Environments

`local`, `staging`, `production` with isolated DB, object storage, provider credentials and webhooks. Docker Compose acceptable for local and early small production if backups, health checks, persistent volumes, safe secrets and restore process exist. Production gateway/reverse proxy exposes only needed ports. PostgreSQL and Redis not publicly addressable. Use managed DB when recovery/operations burden outweighs costs; no automatic claim that bare VPS is always cheaper.

### 9.2. Build/release workflow

On pull request: format/type checks → unit tests → integration/DB contract tests → security scanners → frontend build → optional E2E smoke. On release: immutable image tag, migration preflight, staged deploy, health/readiness, smoke tests, metric guardrails, reversible feature flags. Safe rollback for app version; database backward compatibility required. Do not run destructive SQL migration during uncontrolled deployments.

### 9.3. Observability

Structured logs with `request_id`, `user_id_hash`, `campaign_id_hash` where appropriate, endpoint, status, latency, job ID, provider category and cost; scrub tokens/prompt content. Metrics: request rate/error/p95, queue age/retry/failures, Postgres pool utilization, RAG latency/citation coverage, cache hit rate, provider p95/cost, credit inconsistencies, storage growth. Traces span API→queue→provider→DB without exposing secrets. Alerts: outage, increased 5xx, jobs stuck, webhook failures, backup failure, budget spikes and cross-tenant security events.

## 10. Performance and capacity planning: 1 000 / 2 000 / 5 000 DAU

**Важно:** DAU не равно concurrent users. Ниже только исходные гипотезы для испытаний, не обещание производительности.

| Модель испытаний | 1 000 DAU | 2 000 DAU | 5 000 DAU |
|---|---:|---:|---:|
| 1% одновременных пользователей | 10 | 20 | 50 |
| 5% пик / событие | 50 | 100 | 250 |
| 4 AI-действия на DAU в сутки (гипотеза) | 4 000/сут | 8 000/сут | 20 000/сут |
| Суммарно за 30 дней | 120 000 | 240 000 | 600 000 |

Фактическая нагрузка зависит от числа DM и players, количества долгих stream-запросов, одновременных media jobs, документов, размеров ответов, cache hits и ограничений AI API. Рассчитать отдельно `peak RPS`, `active streams`, `jobs/minute`, `tokens/minute`, `DB QPS`, `storage GB/month` и расходы по тарифам. Держать минимум три профиля k6/Locust: чтение листов персонажей, RAG-чат со streaming, burst генерации media при ограниченном бюджете. Не пытаться имитировать дорогостоящие внешние AI API на полном объёме: использовать mock и отдельный небольшой real-provider canary.

### 10.1. Целевые SLO (предварительные)

- Core REST (кроме AI/job): p95 < 400 мс при согласованной тестовой нагрузке; availability 99,9% в платном production после периода настройки.
- Queue submit: p95 < 500 мс без времени выполнения внешней задачи.
- AI streaming: первый видимый фрагмент p95 < 5 секунд при здоровом провайдере — целевой, не контрактный показатель.
- No tenant data leakage; zero unauthorized access in security acceptance suite.
- Zero double-charge in retry/concurrency test suite.
- Restore drill проходит в рамках утверждённых RPO/RTO.

### 10.2. Когда масштабировать

**Стадия A:** один API deployment + отдельные процессы worker, DB, Redis, storage и backups; можно на одном достаточно мощном VPS при измеренно малой нагрузке.  
**Стадия B:** API replicas за LB и воркеры по очередям; выделить DB отдельно или managed.  
**Стадия C:** scale по p95/error/queue lag/DB pool/provider rate limits, read replicas/partitioning только по необходимости. Изоляция горячих очередей, CDN assets.  
Переход между стадиями определяется SLO, устойчивостью и расходами, **не автоматически при 1 000 или 5 000 DAU**.

## 11. Разработка, этапы и зависимости

| Этап | Deliverables | Критерий перехода |
|---|---|---|
| P0. Audit | current-state, gap-analysis, ADR, access map | известны реальные стек/риски/зависимости |
| P1. Core hardening | authz, migrations, API DTO, logs, config, tests | cross-tenant negative tests green |
| P2. Data & jobs | object storage, queue lifecycle, credits/idempotency | retry-safe charged workflow |
| P3. AI & RAG | providers, ingestion, scoped retrieval, citations, cache | private RAG and source consistency tests |
| P4. Rules & sessions | authoritative mechanics, campaign memory, audit | golden rule suite + DM canon approval |
| P5. Frontend | feature UI, typed API, auth UX, streaming/job states | full E2E critical user journeys |
| P6. Deploy | staging/prod, backup/restore, monitoring, flags | SLO smoke/load/security acceptance |
| P7. Scale | load tests and bottleneck remediation | documented capacity limits and growth plan |

### 11.1. Приоритеты

P0 critical: tenant isolation, billing correctness, safe document handling, server-authoritative calculations, backups, clear state transitions. P1 high: typed contracts, streaming UX, RAG citations, visibility, alerts. P2 later: advanced multi-region, extra VTT integrations, Kubernetes, specialised vector DB.

## 12. Приёмочные тесты — сквозная матрица

| ID | Тест | Доказательство |
|---|---|---|
| ACC-01 | Player одной кампании запрашивает DM-only notes | `403/404`, контент отсутствует в payload/stream |
| ACC-02 | Пользователь подменяет campaign/document ID | ничего не извлекается и не кешируется из чужого scope |
| ACC-03 | Повтор `Idempotency-Key` при media generation | один job / одно списание |
| ACC-04 | Воркер умер после списания резерва | job восстановлен или refund по политике |
| ACC-05 | Prompt injection внутри PDF | LLM не выполняет инструкции PDF, нет эксфильтрации |
| ACC-06 | Удалён / изменён приватный документ | vector index и кэш согласованно инвалидированы |
| ACC-07 | Новая редакция D&D при расчёте персонажа | выбранные ruleset и golden numbers сохраняются |
| ACC-08 | Генерация NPC с DM-approval | память `Draft` до явного `Confirm Canon` |
| ACC-09 | Fake billing webhook / replay | отклонён или dedupe, entitlement не меняется незаконно |
| ACC-10 | Один из AI-провайдеров недоступен | предсказуемая деградация, квота не потеряна |
| ACC-11 | Разрыв SSE в браузере | интерфейс может получить job result без повторной оплаты |
| ACC-12 | Restore из backup в staging | проверенный RPO/RTO и доступность критических данных |
| ACC-13 | Load profile 250 concurrent users | отчёт p95/error, DB/queue/provider bottleneck |
| ACC-14 | Security scan / dependency review | нет неразобранных critical/high рисков к release |
| ACC-15 | Rollback frontend/backend в staging | совместимость схемы и feature flags доказана |

## 13. Definition of Done

Работа по архитектуре считается завершённой, когда: (1) репозиторий проаудирован; (2) архитектурные границы и ADR документированы; (3) схемы API и модели данных соответствуют существующему проекту; (4) backend/front интегрированы по typed contract; (5) правила, авторизация, биллинг и privacy проверяются на сервере; (6) очереди и медиа имеют устойчивые job states; (7) выполнены E2E, security и recovery tests; (8) есть staging, monitoring, backups и runbooks; (9) выполнен согласованный load-test и зафиксированы реальные границы производительности; (10) функциональные требования предыдущего ТЗ не нарушены.

## 14. Дополнительные инструкции для Claude Code

Вместе с документом поставляется **Claude Code Architecture & Security Skill Pack**. Он должен находиться в корне репозитория в `.claude/skills/` и содержит `CLAUDE.md` с глобальными правилами разработки. Skills не дают гарантий безопасности или качества: Claude должен сверять свои изменения с реальным кодом и тестами, а critical изменения требуют human review. Рекомендованный порядок вызова: `/repository-architecture-audit` → `/architecture-decision` → профильный backend/frontend/data skill → `/security-review` → `/test-and-release-gate`.

## 15. Источники и допущения

- [Claude Code Skills — официальная документация](https://code.claude.com/docs/en/skills) — формат `.claude/skills/<name>/SKILL.md`, вызовы `/name`, practices.
- [Anthropic skills — официальный репозиторий](https://github.com/anthropics/skills) — примеры организации и шаблонов Skills.
- [Claude skill authoring best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices) — concise, progressive disclosure, тестирование.
- [FastAPI — Deployment Concepts](https://fastapi.tiangolo.com/deployment/concepts/) — процессы, память и worker scaling.
- [pgvector — официальный репозиторий](https://github.com/pgvector/pgvector) — indexing and vector search.
- [OWASP ASVS 5.0](https://asvs.owasp.org/) — security verification requirements.
- [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/) — prompt injection, data leakage, excessive agency, vector weakness, unbounded consumption.

**Открытые вопросы, которые должен закрыть аудит:** фактический frontend/backend стек; текущие миграции и БД; готовность tenant model; какие платежи уже реализованы; где размещается приложение; есть ли отдельный worker; где живёт object storage; какое покрытие тестами. Цифры SLO и нагрузок являются целевыми гипотезами до замеров.
