# OpenCode: плагины, MCP и будущие уведомления

> Состояние на 19.11.2026. Конфигурация глобальная:
> `C:\Users\user\.config\opencode\opencode.json` (в git не попадает).

## Установленные плагины

| Плагин | Версия | Зачем |
|---|---|---|
| `@plannotator/opencode` | 0.29.0 | визуальный review плана и изменений |
| `@nandoblanco/opencode-local-backup` | 1.1.1 | автоснапшоты файлов перед правками |
| `opencode-subscription-credits-panel` | 0.4.0 | панель расхода квоты в OpenCode Desktop |
| `opencode-navigator` | 1.0.0 | поиск и навигация по сессиям |

`opencode-local-backup` — актуальный пакет вместо `opencode-local-backup`
(старое имя снято с npm). `opencode-subscription-credits-panel` и
`opencode-navigator` — V2-совместимые замены для `opencode-quota` и
`opencode-session-search`: исходные пакеты собраны под V1 и в V2 не проходят
`plugin check`.

Проверка:

```powershell
opencode plugin list
opencode plugin check
```

## Установленные MCP-серверы

| Сервер | Тип | Статус |
|---|---|---|
| `context7` | remote `https://mcp.context7.com/mcp` | connected |
| `github` | remote `https://api.githubcopilot.com/mcp/` | ⚠️ нужен PAT (OAuth не поддерживается) |
| `playwright` | local `npx -y @playwright/mcp@latest` | connected |
| `chrome-devtools` | local `npx -y chrome-devtools-mcp@latest` | connected |

### GitHub: как авторизовать

Remote GitHub MCP (`https://api.githubcopilot.com/mcp/`) не поддерживает
dynamic client registration, поэтому OAuth в OpenCode падает с ошибкой:

```text
Incompatible auth server: does not support dynamic client registration
```

Это ограничение GitHub-сервера, а не ошибка конфигурации. Рабочий путь — PAT.

1. Создать GitHub PAT:
   - fine-grained: доступ к репозиторию RSL, права **Contents: Read**,
     **Metadata: Read**, **Issues: Read**, **Pull requests: Read**;
   - либо classic с scope `repo` (и `read:org`, если нужна организация).
2. Задать переменную окружения (Windows, один раз; после этого перезапустить
   OpenCode Desktop, чтобы процесс её увидел):

```powershell
setx GITHUB_PERSONAL_ACCESS_TOKEN "github_pat_..."
```

3. В глобальном конфиге уже стоит PAT-режим:

```jsonc
"github": {
  "type": "remote",
  "url": "https://api.githubcopilot.com/mcp/",
  "oauth": false,
  "headers": { "Authorization": "Bearer {env:GITHUB_PERSONAL_ACCESS_TOKEN}" }
}
```

4. Перезапустить OpenCode Desktop и проверить:

```powershell
& "$env:LOCALAPPDATA\Programs\ai.opencode.desktop\resources\opencode-cli.exe" mcp list
```

Должно быть `✓ github connected`.

Если после PAT всё равно 403 — проверь:
- доступ токена именно к репозиторию RSL;
- SSO организации GitHub (токен нужно авторизовать для организации);
- не истёк ли токен;
- что в переменной не заглушка `github_pat_...`. Быстрая проверка без вывода секрета:

```powershell
$t=[Environment]::GetEnvironmentVariable('GITHUB_PERSONAL_ACCESS_TOKEN','User')
"length=$($t.Length) trimmed=$($t.Trim().Length)"
```

У реального fine-grained PAT длина обычно ~90+ символов, у classic — ~40.
Значение длиной 14 — это заглушка, GitHub вернёт 401/403.

```powershell
try {
  Invoke-WebRequest -Uri 'https://api.github.com/user' `
    -Headers @{ Authorization = "Bearer $($t.Trim())"; 'User-Agent' = 'opencode' } `
    -UseBasicParsing | Select-Object -ExpandProperty StatusCode
} catch { $_.Exception.Response.StatusCode.value__ }
```

`200` — токен валиден; `401` — токен неверный/просрочен.

### Если после замены токена всё ещё 401

Проверь окружение процесса OpenCode, а не только текущего PowerShell.
`setx` меняет пользовательскую переменную, но **уже запущенный background
service** её не видит. После замены токена:

1. Подтяни User env в текущий PowerShell (это важно: новая вкладка Windows
   Terminal может унаследовать старое окружение родительского процесса):

```powershell
$env:GITHUB_PERSONAL_ACCESS_TOKEN = [Environment]::GetEnvironmentVariable('GITHUB_PERSONAL_ACCESS_TOKEN','User')
$env:GITHUB_PERSONAL_ACCESS_TOKEN.Length
```

Должно быть ~90+.

2. Перезапусти именно background service:

```powershell
& "$env:LOCALAPPDATA\Programs\ai.opencode.desktop\resources\opencode-cli.exe" service restart
```

4. Проверь `mcp list`. Если 401 остался — полностью закрой OpenCode
   Desktop и процесс `opencode-cli`, затем запусти Desktop заново.

### Navigator в Desktop

1. Выбрать сессию/чат.
2. **Ctrl+K** (или **Ctrl+Shift+P**) → **Open Navigator**.
3. Либо иконка правой панели вверху справа → **+** → **Navigator**.
4. В узком окне — **More → Navigator**.
5. Если пункта нет: `/reload`, **Settings → Extensions → Plugins**,
   проверить `opencode-navigator`, при необходимости перезапустить приложение.

`playwright` и `chrome-devtools` нужны для будущего frontend; до этого их можно
не использовать.

## CLI

В этом окружении `opencode` не добавлен в `PATH`; CLI лежит внутри Desktop:

```text
C:\Users\user\AppData\Local\Programs\ai.opencode.desktop\resources\opencode-cli.exe
```

Примеры:

```powershell
& "$env:LOCALAPPDATA\Programs\ai.opencode.desktop\resources\opencode-cli.exe" plugin list
& "$env:LOCALAPPDATA\Programs\ai.opencode.desktop\resources\opencode-cli.exe" mcp list
```

## Будущее: уведомления на телефон

**Статус:** отложено, в 2-недельный MVP не входит.

Когда понадобится подтверждение с телефона, правильный слой — не агент, а
серверный плагин:

1. В `opencode.json` добавить `permissions` с `effect: "ask"` для нужных
   действий (например, `python train.py`, `git push`).
2. Плагин слушает `permission.asked` / `question.asked`.
3. Отправляет push в ntfy / Telegram / Web Push.
4. Для approve/deny с телефона вызывает:

```ts
await ctx.permission.reply({ sessionID, requestID, decision: "once" })
```

Варианты:

- **ntfy + `opencode-ntfy` / `opencode-ntfy-smart`** — простое уведомление;
  подтверждать всё равно на компьютере.
- **Pocket Approve** — локальный Web Push или ntfy, approve/deny с телефона.
- **`@freely01/opencode-notify`** — ntfy-кнопки и удалённое управление.
- **Свой локальный плагин** — Telegram-бот или self-hosted ntfy; лучший вариант
  по приватности для данных РЖЯ.

Не использовать публичный `ntfy.sh` для реальных команд, путей и данных:
уведомления могут содержать чувствительный контекст. Для RSL — self-hosted
ntfy, приватный Telegram-бот или локальный Web Push.
