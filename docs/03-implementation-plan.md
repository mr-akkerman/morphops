# MorphOps Web — Пошаговый план реализации

## Стек и решения

**Frontend**: Next.js 14 (App Router) + TypeScript + Tailwind CSS
**Backend**: Next.js API Routes + Python subprocess (FastAPI для агентской логики)
**LLM**: OpenRouter API (OpenAI-compatible)
**БД**: SQLite (better-sqlite3 через Drizzle ORM)
**Стриминг**: Server-Sent Events
**CLI**: Node.js бинарник (`npx morphops-web`)
**Анимации**: Framer Motion
**Подсветка кода**: Shiki

**Архитектурное решение**: Next.js фронт + FastAPI бэк. Причина: переиспользуем всю агентскую логику из morphops (Python), не переписываем её на TypeScript. FastAPI поднимается на `localhost:3848`, Next.js на `localhost:3847`.

---

## Фазы реализации

### Фаза 0 — Структура репозитория (1 день)

**Цель**: создать монорепо с правильной структурой.

#### Задачи:

**0.1** Инициализировать репо:
```
morphops-web/
├── apps/
│   ├── web/          ← Next.js приложение
│   └── agent/        ← Python FastAPI (форк morphops agent)
├── packages/
│   └── cli/          ← CLI launcher (npx morphops-web)
├── package.json      ← workspaces
├── pnpm-workspace.yaml
└── .env.example
```

**0.2** Настроить pnpm workspaces:
```json
// package.json
{
  "name": "morphops-web",
  "private": true,
  "workspaces": ["apps/*", "packages/*"]
}
```

**0.3** Создать `apps/web` через `create-next-app`:
```bash
cd apps && npx create-next-app@latest web \
  --typescript --tailwind --app --no-src-dir --import-alias "@/*"
```

**0.4** Создать `apps/agent` — скопировать `agent/`, `tools/`, `config.py` из morphops:
```
apps/agent/
├── main.py           ← FastAPI entry point (новый)
├── agent/            ← из morphops/agent/
├── tools/            ← из morphops/tools/
├── config.py         ← адаптированный
├── requirements.txt
└── pyproject.toml
```

**0.5** Создать `packages/cli`:
```
packages/cli/
├── bin/
│   └── morphops-web.js   ← CLI скрипт
├── package.json
└── README.md
```

---

### Фаза 1 — Python FastAPI Backend (3-4 дня)

**Цель**: обернуть агентскую логику из morphops в HTTP/SSE API.

#### Задачи:

**1.1** Установить зависимости в `apps/agent/`:
```
fastapi
uvicorn[standard]
sse-starlette
httpx                # для OpenRouter
anthropic            # как fallback
python-dotenv
asyncpg
paramiko
mcp
structlog
```

**1.2** Адаптировать `config.py`:
- Убрать Telegram-специфичные переменные
- Добавить `OPENROUTER_API_KEY`
- Добавить `PORT` (дефолт 3848)
- Сохранить все остальные (DB_DSN, SSH_*, лимиты)

**1.3** Создать OpenRouter-адаптер `apps/agent/llm/openrouter.py`:
```python
# Обёртка над httpx для вызовов OpenRouter
# OpenAI-compatible API: /v1/chat/completions
# Поддержка streaming (SSE)
# Поддержка tool use (function calling формат)
# Маппинг между Anthropic tool_use ↔ OpenAI function calling
```

Ключевые методы:
```python
async def complete(messages, tools, model, stream=True) -> AsyncIterator[Delta]
async def list_models() -> list[ModelInfo]
```

**1.4** Адаптировать `agent/loop.py` для работы с OpenRouter:
- Заменить `anthropic.AsyncAnthropic` на `OpenRouterClient`
- Унифицировать формат tool_use (Anthropic vs OpenAI function calling)
- Сохранить весь остальной ReAct-цикл без изменений

Маппинг форматов:
```python
# Anthropic format (входной)
{"type": "tool_use", "id": "...", "name": "...", "input": {...}}

# OpenAI format (для OpenRouter)
{"type": "function", "function": {"name": "...", "arguments": "{...}"}}
```

**1.5** Создать `apps/agent/main.py` — FastAPI сервер:

**Эндпоинты**:
```
POST /api/sessions              → создать новую сессию, вернуть session_id
GET  /api/sessions              → список сессий
DELETE /api/sessions/{id}       → удалить сессию (сбросить историю)

POST /api/chat                  → отправить сообщение, SSE-стрим шагов
POST /api/chat/confirm          → ответить на confirmation gate
POST /api/chat/stop             → прервать текущий запрос

GET  /api/tools                 → список инструментов (built-in + custom)
POST /api/tools                 → создать инструмент (write_tool)
DELETE /api/tools/{name}        → удалить инструмент

GET  /api/context               → список контекстных файлов
POST /api/context               → создать/обновить контекстный файл
GET  /api/context/{name}        → содержимое файла
DELETE /api/context/{name}      → удалить

GET  /api/mcp                   → список MCP серверов
POST /api/mcp                   → установить MCP сервер
POST /api/mcp/{name}/connect    → подключить
POST /api/mcp/{name}/disconnect → отключить
POST /api/mcp/{name}/trust      → доверять
DELETE /api/mcp/{name}          → удалить

GET  /api/models                → список моделей OpenRouter
GET  /api/settings              → текущие настройки
PATCH /api/settings             → обновить настройки

GET  /api/env                   → список env переменных (ключи, не значения)
POST /api/env                   → сохранить env переменную
```

**1.6** Реализовать SSE-стриминг для `/api/chat`:

```python
# SSE события:
data: {"type": "thinking", "content": "..."}
data: {"type": "tool_call", "name": "...", "input": {...}, "call_id": "..."}
data: {"type": "tool_result", "call_id": "...", "result": "...", "duration_ms": 123, "success": true}
data: {"type": "confirmation_required", "id": "...", "description": "...", "timeout": 30}
data: {"type": "answer", "content": "..."}         # может быть несколько (стриминг)
data: {"type": "error", "message": "..."}
data: {"type": "done"}
```

**1.7** Реализовать Confirmation через long-polling или SSE:
- При `confirmation_required` событии UI показывает диалог
- Пользователь нажимает кнопку → `POST /api/chat/confirm {"id": "...", "approved": true}`
- FastAPI сигналит asyncio.Event → агент продолжает

**1.8** Реализовать хранение сессий в памяти (dict session_id → AdminAgent instance):
```python
sessions: dict[str, AdminAgent] = {}
```
(SQLite для персистентности — фаза 3)

**1.9** Настроить CORS для `http://localhost:3847`:
```python
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3847"])
```

**1.10** Протестировать через curl/httpie вручную все эндпоинты.

---

### Фаза 2 — Next.js Frontend: Базовый чат (4-5 дней)

**Цель**: рабочий чат с отображением шагов агента в стиле Cursor.

#### Задачи:

**2.1** Настроить Tailwind с кастомной темой в `tailwind.config.ts`:
```typescript
colors: {
  bg: { primary: '#0d0d0d', secondary: '#141414', tertiary: '#1a1a1a' },
  accent: { primary: '#7c5cfc', hover: '#6a4de8' },
  border: { primary: '#2a2a2a', secondary: '#333' },
  text: { primary: '#e8e8e8', secondary: '#888', muted: '#555' },
  success: '#3fb950',
  error: '#f85149',
  warning: '#d29922',
}
```

**2.2** Установить зависимости `apps/web`:
```bash
pnpm add framer-motion shiki react-markdown remark-gfm zustand swr
pnpm add -D @types/node
```

**2.3** Создать базовый layout `apps/web/app/layout.tsx`:
- Импортировать шрифты: `Inter` (sans) и `JetBrains Mono` (mono) через `next/font/google`
- Установить `bg-[#0d0d0d] text-[#e8e8e8] min-h-screen`

**2.4** Создать главную страницу `apps/web/app/page.tsx`:
```typescript
// Трёхколоночный layout:
// [Sidebar 260px] [Main area flex-grow]
// Main = [Messages scrollable] + [Input fixed bottom]
```

**2.5** Создать компонент `Sidebar`:

Секции:
- Tools (built-in + custom)
- Context Files
- MCP Servers
- Settings (внизу)

**2.6** Создать Zustand store `apps/web/store/chat.ts`:
```typescript
interface ChatStore {
  messages: Message[];
  isStreaming: boolean;
  currentStep: AgentStep | null;
  confirmationRequest: ConfirmationRequest | null;
  sendMessage: (text: string) => void;
  confirm: (id: string, approved: boolean) => void;
  stop: () => void;
}
```

**2.7** Создать типы `apps/web/types/agent.ts`:
```typescript
type AgentStepType = 'thinking' | 'tool_call' | 'tool_result' | 'answer' | 'confirmation_required';

interface AgentStep {
  type: AgentStepType;
  content?: string;
  toolName?: string;
  toolInput?: Record<string, unknown>;
  toolResult?: string;
  callId?: string;
  durationMs?: number;
  success?: boolean;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  steps: AgentStep[];  // все шаги агента для этого сообщения
  timestamp: Date;
}
```

**2.8** Реализовать SSE-клиент `apps/web/lib/sse-client.ts`:
```typescript
async function* streamChat(text: string, sessionId: string): AsyncGenerator<AgentStep> {
  const response = await fetch('/api/proxy/chat', { method: 'POST', body: ... });
  const reader = response.body.getReader();
  // parse SSE lines, yield AgentStep objects
}
```

**2.9** Создать компоненты шагов:

`components/steps/ThinkingStep.tsx`:
- Accordion (свёрнут по умолчанию, клик разворачивает)
- Анимация высоты через Framer Motion
- Левая граница `3px solid #7c5cfc`
- Курсив, цвет `#9988cc`

`components/steps/ToolCallStep.tsx`:
- Заголовок с именем инструмента и спиннером
- JSON viewer для input (Shiki highlight)
- Статус-иконка: ⟳ / ✅ / ❌
- Время выполнения

`components/steps/ToolResultStep.tsx`:
- Зелёная/красная левая граница
- Текст результата (mono font)
- Время выполнения справа

`components/steps/ConfirmationStep.tsx`:
- Жёлтая граница
- Текст операции
- Кнопки Подтвердить/Отменить
- Прогресс-бар таймаута

`components/steps/AnswerStep.tsx`:
- Аватар + "Assistant"
- Markdown рендеринг через `react-markdown`
- Code blocks через Shiki

**2.10** Создать компонент `MessageBubble.tsx`:
- Оборачивает все шаги одного ответа ассистента
- Шаги появляются по одному по мере прихода SSE событий

**2.11** Создать `InputArea.tsx`:
- `<textarea>` с auto-resize
- Кнопки Send / Stop / Attach file
- `Cmd+Enter` для отправки
- Disable во время стриминга

**2.12** Создать Next.js API route `apps/web/app/api/proxy/[...path]/route.ts`:
- Проксирует все запросы к FastAPI на `localhost:3848`
- Прозрачный проброс SSE
- Добавляет session_id из cookies

**2.13** Базовый онбординг-экран при первом запуске (нет API ключа):
- Поле для OpenRouter API Key
- Дроп-даун модели
- Кнопка "Начать"
- Сохраняет в `.env` через `POST /api/settings`

**2.14** Протестировать полный флоу: ввод → стриминг → отображение шагов.

---

### Фаза 3 — Sidebar: Инструменты, Контекст, MCP (3 дня)

**Цель**: полнофункциональный sidebar для управления агентом.

#### Задачи:

**3.1** `ToolsPanel.tsx`:
- Загрузка `GET /api/tools` через SWR
- Список built-in инструментов (только просмотр)
- Список custom инструментов с кнопками [edit] [delete]
- Кнопка "+ Создать инструмент" → открывает `ToolEditorModal`

**3.2** `ToolEditorModal.tsx`:
- Поле имени
- Code editor для Python кода (Monaco Editor или CodeMirror 6)
- Кнопка "Сохранить" → `POST /api/tools`
- Подсветка синтаксиса Python

**3.3** `ContextPanel.tsx`:
- Загрузка `GET /api/context` через SWR
- Список файлов с иконками и размерами
- Клик → `ContextEditorModal`
- Кнопка "+ Добавить контекст"

**3.4** `ContextEditorModal.tsx`:
- Поле имени файла
- Markdown editor (простой textarea с превью)
- Превью через `react-markdown`

**3.5** `MCPPanel.tsx`:
- Загрузка `GET /api/mcp`
- Карточки серверов: имя, статус (● / ○), количество инструментов
- Кнопки Connect/Disconnect, Trust/Untrust
- Кнопка "+ Установить MCP сервер" → `MCPInstallModal`

**3.6** `MCPInstallModal.tsx`:
- Поле package (e.g., `mcp-server-postgres`)
- Дроп-даун manager: `uvx` / `npx`
- Env vars (key-value pairs)
- Кнопка "Установить"

**3.7** `EnvVarsPanel.tsx` (внутри Settings):
- Список ключей env (значения скрыты)
- Возможность добавить новый
- Предупреждение о защищённых переменных

**3.8** Реализовать drag-to-resize для sidebar.

---

### Фаза 4 — Model Picker и OpenRouter (2 дня)

**Цель**: выбор модели из OpenRouter, смена на лету.

#### Задачи:

**4.1** Создать API route `GET /api/models`:
- Запрашивает `https://openrouter.ai/api/v1/models`
- Фильтрует только модели с `supports_function_calling: true`
- Группирует по провайдеру
- Кэширует на 5 минут

**4.2** `ModelPicker.tsx` (в Header):
- Dropdown с группировкой по провайдеру
- Поиск по имени
- Иконки провайдеров (Anthropic, OpenAI, Google, Meta, ...)
- Индикатор `supports_tool_use`
- Цена ($/1M tokens) из OpenRouter
- Поле для кастомного model ID

**4.3** Сохранять выбранную модель:
- В localStorage для UI
- Передавать в каждый `/api/chat` запрос

**4.4** Показывать предупреждение если модель не поддерживает tool use (агент не сможет использовать инструменты).

**4.5** Логика fallback: если OpenRouter недоступен → показать предустановленный список популярных моделей.

---

### Фаза 5 — Settings и конфигурация (1 день)

**Цель**: все настройки доступны из UI.

#### Задачи:

**5.1** `SettingsModal.tsx` с секциями:

*API & Model:*
- OpenRouter API Key (masked input)
- Default model

*Agent Limits:*
- Max Iterations (slider 5-30)
- Max History Pairs (slider 10-50)
- Tool Timeout (slider 10-120 сек)

*Database:*
- DB_DSN (masked)
- Read-only mode toggle

*SSH:*
- SSH_HOST, SSH_USER, SSH_PORT
- SSH_PASS или SSH_KEY (переключатель)

*Danger Zone:*
- Кнопка "Reset Session" (сброс истории)
- Кнопка "Reset All" (полный сброс как `/reset` в Telegram)

**5.2** Реализовать `PATCH /api/settings` в FastAPI:
- Обновляет конфиг в памяти
- Записывает в `.env` для persistence

**5.3** `GET /api/health` — healthcheck эндпоинт:
```json
{
  "status": "ok",
  "python_version": "3.12",
  "agent_ready": true,
  "openrouter_connected": true
}
```

---

### Фаза 6 — Персистентность (SQLite) (2 дня)

**Цель**: история не теряется между перезапусками.

#### Задачи:

**6.1** Установить Drizzle ORM:
```bash
cd apps/web && pnpm add drizzle-orm better-sqlite3
pnpm add -D drizzle-kit @types/better-sqlite3
```

**6.2** Схема БД `apps/web/db/schema.ts`:
```typescript
// sessions — диалоговые сессии
// messages — сообщения (user + assistant)
// agent_steps — шаги агента для каждого сообщения
// custom_tools — пользовательские инструменты
// context_files — контекстные файлы
// settings — key-value настройки
```

**6.3** Миграции через `drizzle-kit`:
```bash
pnpm drizzle-kit generate
pnpm drizzle-kit migrate
```

**6.4** Сессии в UI:
- `SessionList.tsx` в sidebar (история чатов, как у ChatGPT)
- Переключение между сессиями
- Переименование сессий
- Удаление

**6.5** При загрузке сессии — восстанавливать историю в FastAPI агенте:
```
GET /api/sessions/{id}/history → список сообщений
POST /api/sessions/{id}/restore → передать историю в AdminAgent
```

---

### Фаза 7 — CLI Launcher (1 день)

**Цель**: запуск одной командой `npx morphops-web`.

#### Задачи:

**7.1** Создать `packages/cli/bin/morphops-web.js`:
```javascript
#!/usr/bin/env node
const { spawn } = require('child_process');
const open = require('open');
const waitOn = require('wait-on');
const path = require('path');
const os = require('os');

const WEB_PORT = process.env.PORT || 3847;
const API_PORT = 3848;

// 1. Найти Python в системе
// 2. Запустить FastAPI: uvicorn main:app --port 3848
// 3. Запустить Next.js: node .next/standalone/server.js
// 4. Ждать запуска обоих (waitOn)
// 5. Открыть браузер
// 6. Graceful shutdown по Ctrl+C
```

**7.2** Добавить зависимости в `packages/cli/package.json`:
```json
{
  "dependencies": {
    "open": "^10",
    "wait-on": "^8"
  },
  "bin": {
    "morphops-web": "./bin/morphops-web.js"
  }
}
```

**7.3** Собрать Next.js в standalone режиме:
```bash
# next.config.ts
output: 'standalone'
```
Это создаёт `/.next/standalone/` — полностью портабельный сервер.

**7.4** Bundling Python зависимостей (опционально для v1):
- Либо требовать Python 3.11+ установленный глобально
- Либо использовать `uv` (быстрый менеджер) для создания venv

**7.5** `packages/cli/package.json` с lifecycle скриптом:
```json
{
  "postinstall": "node scripts/setup-venv.js"
}
```

**7.6** Publish на npm как `morphops-web`.

---

### Фаза 8 — Полировка UX (2 дня)

**Цель**: довести до уровня Cursor по ощущению.

#### Задачи:

**8.1** Анимации появления сообщений (Framer Motion):
```typescript
// AnimatedMessage.tsx
const variants = {
  hidden: { opacity: 0, y: 8 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.2 } }
}
```

**8.2** Анимация accordion для thinking steps.

**8.3** Спиннер для tool execution + плавный переход к результату.

**8.4** Toast-уведомления (`sonner` или самописные):
- "Инструмент создан: redis_tools"
- "MCP сервер подключён: postgres (8 инструментов)"
- "Ошибка: ..."

**8.5** Keyboard shortcuts:
- `Cmd+K` → фокус на поле ввода
- `Cmd+R` → сброс сессии
- `Cmd+/` → открыть settings
- `Esc` → закрыть любой модал

**8.6** Drag & drop загрузка файлов (на поле ввода):
- Показать preview имени файла
- Загрузить как attachment к сообщению

**8.7** Copy to clipboard кнопки:
- На каждом code block в ответах ассистента
- На JSON в tool calls

**8.8** Scroll to bottom при новых сообщениях (с возможностью скролла вверх).

**8.9** Empty state (первый запуск без сообщений):
```
◆ MorphOps Web
Спроси что-нибудь или подключи систему для управления.

[Подключить PostgreSQL] [Загрузить API-документацию] [Установить MCP-сервер]
```

**8.10** Responsive layout (минимум для ноутбуков 1280px+). Mobile — out of scope v1.

---

### Фаза 9 — Тестирование и документация (2 дня)

#### Задачи:

**9.1** E2E тест основного флоу (Playwright):
- Открыть приложение
- Ввести сообщение
- Убедиться что появились шаги агента
- Убедиться что появился финальный ответ

**9.2** Unit тесты FastAPI:
- `test_openrouter_adapter.py`
- `test_agent_loop.py` (мок OpenRouter)
- `test_sse_format.py`

**9.3** README.md:
```markdown
# MorphOps Web

npx morphops-web

Требования: Node.js 20+, Python 3.11+
```

**9.4** `.env.example` с комментариями.

**9.5** Changelog + RELEASE.md.

---

## Порядок разработки (хронология)

```
Неделя 1:
  - Фаза 0: Структура репо (1 день)
  - Фаза 1: Python FastAPI backend (4 дня)

Неделя 2:
  - Фаза 2: Next.js базовый чат (5 дней)

Неделя 3:
  - Фаза 3: Sidebar (3 дня)
  - Фаза 4: Model picker (2 дня)

Неделя 4:
  - Фаза 5: Settings (1 день)
  - Фаза 6: SQLite (2 дня)
  - Фаза 7: CLI launcher (1 день)
  - Фаза 8: Полировка (2 дня)

Неделя 5:
  - Фаза 9: Тесты и документация (2 дня)
  - Буфер и фиксы (3 дня)
```

**Итого**: ~5 недель для v1.

---

## Приоритизация MVP

Если нужен MVP быстрее — вот что обязательно для первого релиза:

**Must have (MVP)**:
- Фаза 0 — структура
- Фаза 1 — FastAPI backend
- Фаза 2 — базовый чат (без sidebar)
- Фаза 4 — model picker (только OpenRouter key)
- Фаза 7 — CLI launcher

**Nice to have (v1.1)**:
- Фаза 3 — sidebar
- Фаза 5 — settings
- Фаза 6 — SQLite

**v2**:
- Фаза 8 — полировка
- Фаза 9 — тесты

MVP можно сделать за 2 недели.

---

## Ключевые риски и mitigation

| Риск | Вероятность | Mitigation |
|---|---|---|
| OpenRouter tool use не работает для некоторых моделей | Высокая | Показывать предупреждение, тестировать список совместимых моделей |
| Python subprocess не запускается на Windows | Средняя | Тестировать на Windows, добавить WSL-инструкции |
| SSE обрывается при долгих задачах | Средняя | Keepalive ping каждые 15 сек |
| Next.js standalone + Python subprocess — упаковка сложная | Высокая | Требовать Python глобально установленным (не bundling) |
| Hot-reload Python инструментов не работает в production | Низкая | Тестировать явно, добавить watchdog |

---

## Структура финального проекта

```
morphops-web/
├── apps/
│   ├── web/                          ← Next.js 14
│   │   ├── app/
│   │   │   ├── layout.tsx
│   │   │   ├── page.tsx              ← Главная (чат)
│   │   │   ├── onboarding/
│   │   │   │   └── page.tsx          ← Онбординг (первый запуск)
│   │   │   └── api/
│   │   │       └── proxy/
│   │   │           └── [...path]/
│   │   │               └── route.ts  ← Прокси к FastAPI
│   │   ├── components/
│   │   │   ├── layout/
│   │   │   │   ├── Header.tsx
│   │   │   │   ├── Sidebar.tsx
│   │   │   │   └── MainArea.tsx
│   │   │   ├── chat/
│   │   │   │   ├── MessageList.tsx
│   │   │   │   ├── MessageBubble.tsx
│   │   │   │   ├── InputArea.tsx
│   │   │   │   └── EmptyState.tsx
│   │   │   ├── steps/
│   │   │   │   ├── ThinkingStep.tsx
│   │   │   │   ├── ToolCallStep.tsx
│   │   │   │   ├── ToolResultStep.tsx
│   │   │   │   ├── ConfirmationStep.tsx
│   │   │   │   └── AnswerStep.tsx
│   │   │   ├── sidebar/
│   │   │   │   ├── ToolsPanel.tsx
│   │   │   │   ├── ContextPanel.tsx
│   │   │   │   └── MCPPanel.tsx
│   │   │   └── modals/
│   │   │       ├── ToolEditorModal.tsx
│   │   │       ├── ContextEditorModal.tsx
│   │   │       ├── MCPInstallModal.tsx
│   │   │       └── SettingsModal.tsx
│   │   ├── store/
│   │   │   ├── chat.ts               ← Zustand: сообщения, стриминг
│   │   │   ├── agent.ts              ← Zustand: инструменты, MCP, контекст
│   │   │   └── settings.ts           ← Zustand: модель, конфиг
│   │   ├── lib/
│   │   │   ├── sse-client.ts         ← SSE парсер
│   │   │   ├── api.ts                ← Fetch-обёртки
│   │   │   └── utils.ts
│   │   ├── types/
│   │   │   └── agent.ts              ← Типы AgentStep, Message и т.д.
│   │   ├── db/
│   │   │   ├── schema.ts             ← Drizzle схема
│   │   │   └── index.ts              ← Drizzle instance
│   │   └── public/
│   │       └── fonts/
│   │
│   └── agent/                        ← Python FastAPI
│       ├── main.py                   ← FastAPI app
│       ├── llm/
│       │   └── openrouter.py         ← OpenRouter клиент
│       ├── agent/                    ← из morphops (адаптированный)
│       ├── tools/                    ← из morphops
│       ├── config.py
│       └── requirements.txt
│
├── packages/
│   └── cli/
│       ├── bin/
│       │   └── morphops-web.js       ← CLI entry point
│       ├── scripts/
│       │   └── setup-venv.js         ← Настройка Python venv
│       └── package.json
│
├── package.json                      ← pnpm workspaces
├── pnpm-workspace.yaml
├── .env.example
└── README.md
```
