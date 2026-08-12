# Finalize: android-fling-perf

**Date:** 2026-08-12
**Rounds run:** 1 (of 3 max)
**Exit:** PASS

Скоуп: некоммиченный дифф ветки `implementation_android_renderer` — три перф-фикса Android-рендерера тайлов (`crates/osm-tile-engine/src/android_renderer.rs`, `crates/osm-tile-engine/src/tile_request_queue.rs`). TEMP-правка `Samples/android/.../MainActivity.kt` (tile URL → 127.0.0.1 для тестов на USB-девайсе) — вне скоупа ревью, не коммитится.

Контекст фиксов и весь трейл расследования: `swarm-report/upload-freeze-fling-debug.md` (раунды 1-3 + soak + ревью-фиксы + cleanup).

## Rounds

### Round 1

- **Phase 0 (deep scan `/code-review`, workflow):** `effort=high — reason: infra-layer (планировщик загрузки + горячий путь кадра), diff > 150 LOC`. 21 агент, 20 кандидатов → независимая верификация → 3 опровергнуто, 17 подтверждено → 10 уникальных дефектов после дедупа.
  **Важно:** первый запуск завершился с «no findings survived verification», но все 4 finder-агента упали на лимите сессии — это не PASS, а несостоявшийся прогон. Перезапущен полностью.
  Результат: 4 correctness-BLOCK (из них 3 — регрессии, внесённые самими фиксами №2), 3 PLAUSIBLE, 1 test-coverage, 2 cleanup. Все исправлены или обоснованно вынесены в follow-up (см. ниже).
- **Phase A (code-reviewer):** verdict **PASS**, 0 critical / 0 major / 1 minor (confidence 50) — неточный комментарий у удалённой `URGENT_UPLOADS_PER_FRAME`-ветки (не отражал, что она покрывала и Visible). Совпал с находкой Phase 0 и закрыт вместе с ней. Ревьюер отдельно подтвердил корректность безусловной очистки pending, разделение мнимого/реального gen-гейта, отсутствие голодания Visible в idle/desktop-путях и корректность меток drain-цикла.
- **Phase B (`/simplify`, 4 угла параллельно):** reuse / simplification / efficiency / altitude. Ключевой вывод efficiency: дифф **убирает** больше работы, чем добавляет (удалён `pending_metadata` с O(n)-проходом по плану каждый кадр, refresh-спам, лишние вызовы `render_if_due`); добавленное — 1-3 мкс/кадр (<0.02% бюджета). Применено 6 групп правок, остальное — follow-up.
- **Phase C (pr-review-toolkit):** `skipped — pr-review-toolkit не установлен в этой сессии`.
- **Phase D (эксперты):** триггер сработал только у `performance-expert` (горячий путь рендера + concurrency). Новых модулей / публичных API / сетевого-крипто слоя / новых зависимостей / UI / билд-скриптов дифф не содержит — остальные эксперты не запускались.
  Вердикт: **0 critical**, 1 major (уже в follow-up, не в диффе — гонка `active_fetches`/`abort_handles`), остальное minor/informational. Опроверг гипотезу «128 `TileLoaded` = десятки мс»: декод уже вынесен в loader-поток, обработчик — O(1) хэш-операции + move буфера, батч ≈ единицы-десятки мкс.
- **`/check` после раунда:** PASS — `cargo test -p osm-tile-engine --features desktop` **139 passed, 1 ignored**; `cargo check --workspace` OK; `cargo check --features desktop --all-targets` 0 warnings; android-сборка (arm64-v8a) OK, 4 предупреждения — все pre-existing (сверено через `git stash`).

## Исправленные BLOCK-находки (Phase 0)

| # | Дефект | Исправление |
|---|---|---|
| 1 | Резерв слотов клампился по `available_slots` → при насыщении `general_slots = 0`, Visible не запрашивался вообще (худший случай — источник с 404 на родительских зумах: пустая карта весь жест) | `split_budget(...)` с инвариантом `reserved ≤ total/2`, `general ≥ 1` при `total ≥ 1`; тест `saturated_slots_still_serve_visible_tiles` (на старом коде даёт 0 Visible) |
| 2 | Инвариант «один fetch на тайл», на который опиралась безусловная очистка pending, нарушался веткой RetainPlan (принудительный `active_fetches.remove` у завершившейся задачи) | Снимать из `active_fetches` только реально отменённую задачу (`AbortHandle::is_finished`, доступ через `Entry::Occupied`); завершившуюся снимает `apply_decoded_result`. Остаточное окно — наносекунды, зафиксировано комментарием |
| 3 | Удаление `is_request_stale` вернуло дубль-фетчи через replay-путь `requeue_best_for_tile` (вторая закачка тайла, уже лежащего в `loaded_tiles`) | `settle_completed_fetch(id, delivered)`: при успешной доставке отложенный дубль отбрасывается, при ошибке — прежний replay. Тесты на оба случая |
| 4+5 | Разделение upload-полос заменило `priority <= Fallback` на `== Fallback` → потолок Visible в покое упал 4→2; полоса была аддитивной → потолок кадра вырос 4→6 (~5.4 мс против калиброванных ~3.6 мс) | Единый потолок кадра (4 в обоих режимах, как до фикса), Fallback **вырезается** из него, не добавляется; чистая `upload_lanes` + тест `upload_lanes_keep_one_frame_ceiling` |
| 8 | У headline-фикса не было регрессионного теста (существующий проверял однострочную обёртку и прошёл бы при откате фикса) | Тело ветки извлечено в `handle_tile_loaded`; тест `arriving_result_always_clears_pending_bookkeeping` (устаревший generation → pending пуст + тайл в кэше; `error=Some` → pending пуст, кэш пуст). Проверен «красным» на симуляции старого гейта |
| 9, 10 | Мёртвые API после рефактора: параметр `_generation` у `retain_plan`, поле `metadata` у `RenderCommand::TileLoaded` | Удалены; 11 вызовов поправлены. Тип стал самодокументирующим — приём результата больше не зависит от generation |

## Применённые cleanup-правки (Phase B)

1. Дублирование предиката «тайл ждёт заливки в GPU» (нашли все 4 угла) → извлечён `tile_awaiting_upload`, вызывается и в пре-скане, и в цикле; семантика счётчиков `decoded_hit`/`gpu_hit` сохранена.
2. Одна политика вместо двух реализаций → `split_budget(total, reserve_cap, demand)`; `upload_lanes` — тонкая обёртка. Разница в гейте `camera_is_moving` сохранена осознанно и прокомментирована. `fallback_demand` → `.take(RESERVE).count()`.
3. Drain-цикл → `iter::once(cmd).chain(try_iter()).take(MAX)`; ручные локалы убраны. Зафиксировано, что `Take` не дёргает `next()` на N+1-й итерации (команда не теряется).
4. `tile_result_still_wanted` инлайнен, локал переименован в `was_pending`; слабый тест удалён.
5. Комментарии-инварианты, снимающие риск регресса: `generation` — тег корреляции и tie-break, **не** признак актуальности; `FALLBACK_SLOT_RESERVE` — временная квота поверх строгой сортировки; перекрёстная ссылка drain ↔ `camera_driven`-байпас.
6. Мелочи: hoist инварианта цикла, `forget_pending_tile`, `Entry::Occupied` вместо двойного lookup, тестовые хелперы (`oversubscribed_moving_worker`, `make_worker`).

## Remaining findings (не блокируют PASS)

| Severity | Confidence | Категория | Находка | Фаза |
|---|---|---|---|---|
| WARN | 70 | perf | Upload-резерв ополовинивает Visible-тир именно в момент одновременного созревания обеих очередей (конец fling). Соответствует задокументированной таблице и покрыт тестом; предложено отслеживать отдельной метрикой в следующем soak, код не менять | D |
| NIT | 85 | perf | Дублирующий `loaded_tiles.contains_key` (~3-6 мкс/кадр) — осознанная цена единого предиката, исправление вернуло бы риск рассинхронизации | D |

## Follow-ups (зафиксированы в debug-артефакте)

**Приоритетный:** слияние `active_fetches` + `abort_handles` в `HashMap<TileId, FetchState>` — закрывает признанную остаточную гонку и убирает нужду спрашивать состояние у tokio (все переходы на одном потоке, гонка искусственная). Подтверждён `performance-expert` как единственный механизм в диффе, способный потратить лишний fetch+decode без сигнала в телеметрии.

Далее по убыванию: архитектурный fair-share по тирам (квота — спецкейс: голодают одинаково LookAhead/Periphery/Child) либо переранжирование парентов; извлечение `apply_command -> ControlFlow` + переформатирование (~250 строк, отдельный коммит); `settle_completed_fetch` → `drop_deferred_request`; лимит и eviction для дискового кэша (растёт ~31 МБ/мин на холодных областях, ~1.8 ГБ/час — не имеет лимита вовсе).

**Понижены после экспертной оценки:** кап дренажа по времени (гипотеза «десятки мс» опровергнута — обработчик O(1), декод в другом потоке; закрывать замером, а не переписыванием), ранний выход из upload-цикла (5-15 мкс/кадр — ниже разрешения замеров, меняет семантику счётчиков), двухпроходный upload (счётчики независимы, порядок обхода не влияет на гарантию доли).

## Acknowledged risks

- Pinch-zoom не покрыт автоматическими прогонами (adb не умеет multitouch) — проверен пользователем вручную.
- Выводы `performance-expert` по стоимости батча получены чтением кода, не профилировщиком — помечены как теоретические; способ эмпирического закрытия описан в его отчёте.

## Commits added during finalize

Нет — все изменения остаются в рабочем дереве некоммиченными (коммит не запрашивался).
