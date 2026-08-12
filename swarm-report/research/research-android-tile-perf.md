# Research: Производительность рендеринга тайлов и скролла на Android

Date: 2026-08-12
Experts consulted: Codebase (Explore), Web (source-researcher/web), Docs (source-researcher/library-docs)
Auto-review mode: tech-sanity

## Problem / Question Summary

На ПК (RTX 3070) движок работает хорошо, на Android — низкий FPS при скролле/зуме, рывки при подгрузке тайлов и просадка при плотном контенте (города). Задача: полный аудит алгоритмов и конвейера рендеринга, сравнение с практиками зрелых картографических движков (MapLibre, Tangram, Organic Maps) и игровой индустрии (predictive culling, streaming), на выходе — приоритизированный список проблем.

**Важный факт, вскрытый аудитом:** Android-сборка сейчас идёт **только по растровому пути** (`scripts/build-android.sh:37` собирает без `vector`; JNI жёстко создаёт `TileFormat::Raster` — `jni_bridge.rs:54-58`). Просадка «в городах» на Android идёт через PNG-декод плотных тайлов + churn загрузок, а не через lyon. Векторные находки (группа D) — про десктоп-города и будущий Android-вектор.

---

## Приоритизированный список проблем (по влиянию на производительность)

### Группа A — максимальный эффект

**A1. На Android принудительно включён GL-бэкенд вместо Vulkan** — `android_renderer.rs:5420-5423` (комментарий: «эмуляторный Vulkan был ненадёжен»).
Что: wgpu на реальных устройствах работает через GLES, хотя Vulkan доступен почти на всех целевых девайсах. Почему важно: на GLES `PipelineCache` **не работает вообще** (docs.rs wgpu 30, T1) — каждый старт/пересоздание surface = полная компиляция шейдеров через naga; `write_texture`/смена состояния дороже; все Vulkan-TBR-оптимизации Khronos (load/store ops, transient attachments, узкие барьеры) недоступны; GLES downlevel-лимиты режут `max_texture_dimension_2d` до 2048. Зачем: включить Vulkan на реальных устройствах (fallback на GL только для эмулятора), передавать `PipelineCache` с персистентным per-device файлом — уберёт jank первого запуска и удешевит весь GPU-путь. Исторический краш Mali уже починен в wgpu 28.0.1 (входит в 30.0.0).

**A2. План загрузки тайлов (~1000 записей) строится и сортируется каждый кадр на render-потоке, ⅔ выбрасывается** — `tile_plan.rs:45, 95, 256-289`; `android_renderer.rs:4426-4457`.
Что: `offscreen_buffer_multiplier = 1.5` даёт площадь плана **16× экрана** (для 1080×2340 — цикл по ~1080 клеткам, ~1000 вставок в HashMap каждый кадр), затем сортировка и обрезка до `plan_cap = 326`. Почему важно: это чистый CPU-налог на том же потоке, который должен уложить кадр в 16 мс; на RTX-десктопе он тонет в бюджете, на мобильном CPU — нет. Зачем: пересчитывать план **только при смене целочисленного набора видимых тайлов** (триггер уже существует — механизм `request_generation` из коммита 1b4f51b), и/или сузить периферию на мобильных. Индустрия (MapLibre) держит планирование off-thread с coalescing state machine.

**A3. `RetainPlan` (HashSet на 326 элементов) шлётся каждый кадр + полная перестройка BinaryHeap очереди** — `android_renderer.rs:4226-4241`; `tile_request_queue.rs:94-107`.
Что: аллокация + отправка HashSet в канал 60 раз/с и `prune + rebuild` кучи на приёме. Почему важно: вторая половина того же per-frame налога, плюс постоянный allocator churn. Зачем: слать retain-план только при смене поколения плана (same trigger as A2), обновлять очередь инкрементально.

**A4. Overdraw на tiled-GPU: непрозрачные тайлы рисуются с `ALPHA_BLENDING` поверх stale-слоя + отдельный clear-pass** — `android_renderer.rs:5646, 6105-6120, 6144-6162`.
Что: базовая карта блендится, под ней полностью перекрываемый stale-слой, перед этим весь экран очищается отдельным render pass. Почему важно: Mali/Adreno — tile-based GPU; блендинг отключает hidden-surface removal, каждый пиксель становится read-modify-write, fill-rate и bandwidth умножаются (ARM/Khronos, T1/T2 — прямая рекомендация избегать). Десктопный immediate-mode GPU это прощает — отсюда и разница «на ПК всё хорошо». Зачем: отдельный opaque-pipeline (без blend) для полностью непрозрачных тайлов, не рисовать stale-тайлы, полностью перекрытые свежими, clear делать `LoadOp::Clear` основного pass, а не отдельным pass.

**A5. GPU-uploads выполняются синхронно на render-потоке внутри кадра, каждый `write_*` — свежая staging-аллокация** — `android_renderer.rs:4360-4379, 5952, 5992-6014`.
Что: до 4 × 256 КБ `write_texture` на кадр в движении; для вектора — создание пары `wgpu::Buffer` на каждый chunk прямо в кадре. Официальные доки wgpu (T1): каждый `write_buffer`/`write_texture` на native выделяет новую staging-память; для частых мелких загрузок рекомендован `StagingBelt`/пулы. На мобильных GPU часто нет transfer-only queues — распараллелить загрузку нельзя, поэтому важен **бюджет по времени**, а не только по числу тайлов. Зачем: staging belt + пул буферов + тайм-бюджет на uploads в кадре (принцип streaming-budget из игр) — уберёт рывки в момент подгрузки.

**A6. Frame pacing: camera-driven кадры обходят 16-мс gate, `present_mode`/`desired_maximum_frame_latency` не настроены** — `android_renderer.rs:3802-3810, 5849-5882` (grep `present_mode` по crates/ — 0 совпадений).
Что: рендер идёт с частотой прихода `SetCamera` (каждый touch-эвент/fling-тик), а не по vsync; surface конфигурируется `get_default_config()` — Fifo с дефолтной глубиной очереди (~2 кадра лишней задержки). Почему важно: неровный кадровый темп = субъективные рывки при скролле даже при хорошем среднем FPS; лишняя latency = ощущение «ватности» жестов. На Android гарантирован только `Fifo`/`AutoVsync` (T1) — Mailbox запрашивать нельзя без проверки capabilities. Зачем: коалесцировать `SetCamera` до одного кадра на vsync-интервал, выставить `desired_maximum_frame_latency = 1`. Swappy/Choreographer в wgpu/winit из коробки нет — самотактируемый луп остаётся, но должен тикать равномерно.

### Группа B — заметный эффект

**B1. Texture-array 128 МиБ аллоцируется целиком на старте** — `android_renderer.rs:2208, 5671-5684` (512 слоёв × 256 КБ).
На unified memory мид-рейнджа это давит на всю систему (CPU и GPU делят память). Зачем: растить лениво или подбирать ёмкость по классу устройства (`TILE_ARRAY_MIN_LAYERS = 192` уже есть как константа — использовать её как стартовый размер).

**B2. Нет mipmaps** — `mip_level_count: 1`, `mipmap_filter: Nearest` (`android_renderer.rs:5678, 5612`).
Child-fallback рисует тайлы в половинном размере, дробный зум — с минификацией: без мипов это aliasing + некогерентные чтения текстурного кэша (bandwidth — главный дефицит мобильного GPU). Зачем: 1-2 mip-уровня на tile-array, генерация при upload.

**B3. sRGB-кодирование считается `pow()` в фрагментном шейдере на весь экран** — `android_renderer.rs:120-124, 5599-5604, 5876-5879`.
Известный acknowledged risk из `swarm-report/android-emulator-render-finalize.md` («fill-rate impact on low-end GLES — theoretical»). На Vulkan (после A1) можно вернуть sRGB view format и убрать per-fragment преобразование бесплатно.

**B4. Нет `[profile.release]`** — `Cargo.toml` (дефолт: `codegen-units = 16`, без LTO).
Бесплатный CPU-выигрыш (обычно 10-20% на горячем коде) для PNG-декода, тесселяции и планировщика: `lto = "thin"`, `codegen-units = 1`, `panic = "abort"` для Android-таргета.

**B5. Мёртвый fast-path `OSMRGBA1`: write-back не реализован → каждый повторный заход тайла = полный PNG-декод** — `content.rs:200, 233-264` (читатель есть, писателя нет).
Плотные городские PNG декодируются дольше всего — это одна из прямых причин просадки «в городах» на текущем растровом пути. Зачем: дописать write-back декодированного RGBA в диск-кэш (с лимитом — см. C2) либо убрать мёртвый код.

**B6. Приоритеты потоков не выставлены** — grep `setThreadPriority`/`SCHED_` — 0 совпадений.
На big.LITTLE render-worker и decode-пул могут уехать на LITTLE-ядра — «на ПК быстро, на телефоне медленно» частично отсюда. Зачем: поднять приоритет render-потока (`THREAD_PRIORITY_DISPLAY`), decode-пулу — обычный/ниже.

### Группа C — точечный эффект

**C1. UI-поток: два `String.format` + `setText` на каждое изменение камеры** — `OsmMapView.kt:913-917`, `OsmMapController.kt:1085-1092`; плюс двойной touch-обработчик (`OsmMapView.kt:159, 470`). Re-layout View-иерархии поверх SurfaceView на каждый touch-эвент. Зачем: троттлить оверлей (он уже полл-based на 4 Гц для HUD — камера должна так же).

**C2. Кэши: `evict_one`/`allocate` — O(N) сканы; treadmill-риск (326 защищённых из 384 ёмкости); диск-кэш без лимита и eviction** — `android_renderer.rs:638-654, 1682-1751`; `cache.rs`. Игровая параллель — «streaming thrash»: эвикция впритык к спросу + быстрый скролл = постоянная перезагрузка. Зачем: настоящий LRU-список вместо сканов, гистерезис между plan_cap и ёмкостью кэша, лимит диск-кэша.

**C3. Телеметрия неполная на устройстве**: в HUD уходит 6 полей из ~25 (`jni_bridge.rs:212-242`), замеры из коммитов сделаны на эмуляторе. Прежде чем чинить A-группу — снять `avg_render/avg_upload/avg_decode/worst_cmd` на реальном устройстве, это подтвердит/пересортирует приоритеты.

### Группа D — векторный путь (десктоп-города сейчас, Android-вектор в будущем)

**D1. Draw call на каждый chunk + bind group с dynamic offset на каждый тайл** — `android_renderer.rs:6555-6574`. Плотный город = десятки-сотни draw calls. Зачем: батчинг чанков в общие буферы (аналог instanced-pass, уже сделанного для растра в 2a426a9).

**D2. Тесселяция: tolerance не выражен в пикселях, per-feature аллокации, нет лимита геометрии тайла, ретесселяция при возврате зума** — `vector_mesh.rs:120-121, 132, 171, 205-217`; известный кейс `docs/plans/vector-mvt-tiles/rebase-on-update-loading-tiles.md:17`: тайл z0 7.8-31 МБ → `avg_render ≈ 700 мс`. lyon умеет только flattening кривых — симплификацию прямолинейной геометрии (Douglas-Peucker) надо делать самим до тесселяции. Игровая параллель — HLOD: агрегация/упрощение мелкой городской геометрии на средних зумах. Зачем: пиксельный tolerance от зума/DPI, переиспользуемые буферы тесселяции, кап на вершины тайла, кэш сырой геометрии для ретесселяции.

---

## Approaches Found

### Approach 1: Конфигурационные quick-wins (A1 + B3 + B4 + B6 + A6-частично)
- **Description:** Vulkan на реальных устройствах + PipelineCache, `[profile.release]`, приоритеты потоков, `desired_maximum_frame_latency = 1`, sRGB view format. Почти без изменения алгоритмов.
- **Trade-offs:** Быстро и дёшево, но не убирает per-frame CPU-налог планировщика и рывки uploads.
- **Evidence:** Docs-трек (PipelineCache Vulkan-only, Fifo/latency семантика — T1), Codebase (форс-GL :5420, отсутствие profile.release).
- **Compatibility:** Без новых зависимостей; риск — Vulkan-драйверы старых устройств (нужен GL-fallback по allowlist/probe).

### Approach 2: Разгрузка render-потока (A2 + A3 + A5 + A6)
- **Description:** Событийный пересчёт плана (по смене tile-set, не по кадру), инкрементальная очередь, staging-пул + тайм-бюджет uploads, коалесценция SetCamera до vsync.
- **Trade-offs:** Средний объём работы, самый большой выигрыш в плавности; требует аккуратности с инвалидацией плана.
- **Evidence:** Codebase (хот-спот №1-2 аудита), Web (MapLibre: планирование/парсинг off-thread; мобильные GPU без transfer queues → бюджетируем время), Docs (write_* = staging-аллокация на вызов, официальная рекомендация StagingBelt).

### Approach 3: GPU-качество для tiled-архитектур (A4 + B1 + B2)
- **Description:** Opaque-pass без блендинга, отказ от отдельного clear-pass, отсечение полностью перекрытых stale-тайлов, mipmaps, ленивый texture-array.
- **Trade-offs:** Выигрыш в fill-rate/bandwidth — именно то, чем мобильный GPU отличается от RTX 3070; средний объём работы.
- **Evidence:** Web-трек (Khronos Vulkan TBR best practices T1/T2; ARM: blending отключает HSR; partial-redraw контр-продуктивен на tiled GPU), Codebase (ALPHA_BLENDING :5646, clear-pass :6105).

### Side-by-side comparison

| Dimension | 1: Quick-wins | 2: Render-thread | 3: GPU-качество |
|---|---|---|---|
| Effort | S | M | M |
| Ожидаемый эффект | средний-высокий (разблокирует остальное) | высокий (плавность скролла) | высокий (fill-rate/bandwidth) |
| Risk | low (кроме Vulkan-probe) | med | low-med |
| Зависимости | — | лучше после 1 (телеметрия на Vulkan) | частично после 1 (sRGB view) |

Подходы не взаимоисключающие — это последовательность: 1 → (замер на реальном устройстве, C3) → 2 и 3 по данным телеметрии.

## Library / Dependency Recommendations

| Library | Version | KMP | Vulnerabilities | Notes |
|---|---|---|---|---|
| wgpu | 30.0.0 (pinned) | n/a | не проверялось (не в скоупе) | Апгрейд не требуется; фикс Mali-краша уже в 30.0.0. PipelineCache есть в 30 |
| jni | 0.21 → 0.22.4 существует | n/a | не проверялось | Известные лишние Vec-аллокации per-call (issue #252); мост сейчас скалярный и не горячий — апгрейд не приоритет |
| winit | 0.30.13 (pinned) | n/a | не проверялось | Fix surface-recreate-on-resume (#3699/PR #3765) — не проверено, вошёл ли в 0.30.13 |
| Новые зависимости | — | — | — | Не требуются: StagingBelt входит в `wgpu::util` |

## Risks and Concerns

- **Vulkan на реальных устройствах** (A1): драйверы бюджетных устройств капризны — нужен probe + GL-fallback; эмулятор остаётся на GL — severity: major (но управляемо).
- **Замеры делались на эмуляторе**: приоритизация A-группы основана на анализе кода и индустриальных данных, не на профиле реального устройства — сначала C3 — severity: major.
- **Opaque-pass/удаление stale-слоя** (A4): визуальные регрессии на швах parent/child fallback — нужен скриншот-бейзлайн — severity: minor.
- **`handle_intersections = false` в lyon** (D2-смежное): паника/артефакты при самопересечениях — применять только с валидацией данных — severity: minor.
- Проценты из maplibrary.org и подобных T4-источников намеренно не использованы в оценках.

## Recommendation

Порядок: **C3 (телеметрия на реальном устройстве) → Approach 1 (quick-wins, прежде всего Vulkan+PipelineCache и profile.release) → повторный замер → Approach 2 (план/очередь/uploads — главный источник рывков) → Approach 3 (overdraw/mipmaps — главный источник низкого среднего FPS)**. Основание: A1 разблокирует и ускоряет всё остальное и почти бесплатен; A2/A3/A5 — крупнейший CPU-налог render-потока по данным Codebase-аудита; A4/B2 — то самое отличие tiled-GPU от RTX 3070 по T1/T2-источникам Khronos/ARM.

По «игровым» алгоритмам: **motion-based prefetch у нас уже реализован** (`add_look_ahead`, глубина ≤3 по вектору скорости) — это опережает MapLibre (там только zoom-delta prefetch, issue #116); стройте не его, а тайм-бюджеты стриминга (A5) и HLOD-подход для векторных городов (D2). Occlusion culling из AAA-игр для 2D-карты не применим — заслонений нет.

## Эмпирическая проверка на устройстве (2026-08-12, SM-G9750 / Adreno 640 / 60 Гц)

Бейзлайн: `swarm-report/android-device-baseline-sm-g9750.md`. Итоги против гипотез выше:

- **Новая находка №1 (не была в списке): во время длительного fling загрузка тайлов в атлас полностью останавливается** — счётчик uploads не менялся 6 с (864), `active_deferred = 434`, >50% вьюпорта в плейсхолдерах. Дренаж ~120/с начинается только после остановки. Это прямая причина «пустых областей при скролле» — приоритетнее всех гипотез A-группы; требуется разбор гейтинга uploads в движении (`MOVING_UPLOADS_PER_FRAME = 4` должен давать ~240/с, фактически 0).
- **Устойчивый FPS в pan/fling = 60** на этом устройстве; `render_ms ≈ 15-17.6` включает блокировку present на vsync (см. эмпирическую поправку в agent-memory: frame_total ≈ 16.67 и ЕСТЬ 60 fps) — насыщение render-потока по этой метрике не доказано. Реальные провалы: **cold load — min 30 fps**.
- **A1 подтверждён**: стартовый спайк `worst_cmd SurfaceCreated = 168.9 мс` (компиляция пайплайнов на GL без кэша).
- **fetch/decode/upload дёшевы** (≤6.5 / 0.7 / 0.5 мс avg) — B5 (OSMRGBA1) на этом устройстве не критичен; понижен.
- gfxinfo (0% janky, p99 8 мс) относится только к HWUI-оверлею, не к wgpu-поверхности — не использовать как метрику движка.
- Ограничения: pinch-zoom не измерен (adb не умеет multitouch); телеметрия сборки не содержит `plan_size/plan_cap` (расходится с полями, ожидавшимися из аудита кода); debug-APK при release `.so`.

**Уточнённый порядок работ:** (1) разбор и фикс upload-freeze в движении → (2) A1 Vulkan + PipelineCache (168 мс стартовый спайк, headroom) → (3) A2/A3 план-каждый-кадр (подтверждение через профиль после 1-2) → (4) A4/B2 fill-rate (проверять на слабее-чем-S10+ устройствах).

## Known Unknowns

- Реальный профиль времени кадра на целевых устройствах (все опубликованные замеры — эмулятор); разрешается запуском существующей телеметрии на устройстве.
- Поддержка Vulkan/present modes на конкретном парке целевых устройств — разрешается runtime-probe.
- Вошёл ли winit-фикс #3699 (surface recreate on resume) в 0.30.13 — разрешается чтением changelog winit при необходимости.

## Sources

- Codebase: `crates/osm-tile-engine/src/android_renderer.rs` (тред-модель :871-930, план :4426, uploads :5918-6014, GL-форс :5420, passes :6105-6318), `crates/osm-renderer/src/tile_plan.rs`, `tile_request_queue.rs`, `crates/osm-tile-engine/src/vector_mesh.rs`, `crates/osm-loader/src/{cache.rs,content.rs,source.rs}`, `mobile/android/.../OsmMapView.kt`, `OsmMapController.kt`, `scripts/build-android.sh`, `docs/plans/vector-mvt-tiles/*`, `swarm-report/android-emulator-render-finalize.md`.
- Khronos Vulkan Guide — Tile-Based Rendering Best Practices (docs.vulkan.org) [T1/T2].
- ARM developer blog — Mali Abstract Machine Part 2 (tiled GPU, HSR, partial redraw) [T2].
- docs.rs wgpu 30.0.0: PresentMode, Queue::write_buffer/write_buffer_with, PipelineCache, Limits [T1]; gfx-rs/wgpu CHANGELOG (Mali fix 28.0.1), issues #3698, #5293, #5525, #5756 [T2/T4].
- docs.rs lyon_tessellation 1.0.19: FillOptions/StrokeOptions (tolerance 0.1, handle_intersections) [T1].
- MapLibre Native ARCHITECTURE.md + geometry-tile-worker design doc [T2]; maplibre-gl-js issue #116 (нет motion prefetch) [T4]; DeepWiki maplibre-native (collision/LOD — T3, single-source).
- winit issues #3699/#2337, android-activity docs [T1/T2]; Android NDK JNI perf guide, Frame Pacing (Swappy), Thermal API (developer.android.com) [T2]; uniffi design principles (mozilla.github.io) [T2]; jni-rs issue #252 [T2/T3].
- Game-industry: Hoppe geometry clipmaps [T2]; HLOD/streaming budgets/two-phase occlusion — T4 (использованы как принципы, не как числа).
