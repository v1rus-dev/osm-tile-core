# Android device perf baseline — Samsung SM-G9750 (Galaxy S10+)

Baseline «до оптимизаций» для C3 из research-отчёта. Снят 2026-08-12 на ветке
`implementation_android_renderer` (HEAD b5edc17, рабочее дерево чистое, кроме
временной правки MainActivity — см. «Условия воспроизведения»).

## Устройство и окружение

| Параметр | Значение |
|---|---|
| Устройство | Samsung SM-G9750 (Galaxy S10+), serial R58M68MV1AV, USB |
| SoC / GPU | Snapdragon 855 / Adreno 640, `GLES: Qualcomm, Adreno (TM) 640, OpenGL ES 3.2` (dumpsys SurfaceFlinger) |
| ОС | Android 12 |
| Экран | 1440×3040 @ 60 Hz (единственный refresh rate во всех display-режимах), density 3.5 (560 dpi) |
| Поверхность рендера | `resize surface width=1440 height=2730 density=3.50` (минус статус/нав-бары) |
| wgpu backend | `using OpenGL backend for Android wgpu surface` (GL форсирован) |
| Texture array | `adapter max_texture_array_layers=2048, using CAP=512` |
| Rust `.so` | release-профиль, `ANDROID_ABIS=arm64-v8a bash scripts/build-android.sh` (cargo-ndk 4.1.2, NDK 30.0.15729638) |
| APK | `:viewSample:installDebug` (debug-вариант Kotlin-обёртки; сам движок — release .so) |
| Тайл-сервер | локальный Docker `http://127.0.0.1:8080/tile/{z}/{x}/{y}.png` через `adb reverse tcp:8080 tcp:8080`; данные — только Беларусь |
| Камера | Минск 53.9006, 27.5590, zoom 12 (весь тест на z12; зум не менялся) |
| Питание | на USB-кабеле (заряжается, 92–93%) |

## Условия воспроизведения

1. Временная правка (оставлена в рабочем дереве, НЕ коммитить):
   `Samples/android/viewSample/src/main/java/yegor/cheprasov/osmsample/MainActivity.kt` —
   `setTileUrlTemplate(DEV_TILE_URL_TEMPLATE, maxZoom = 20)` вместо публичного OSM-шаблона,
   и `DEV_TILE_URL_TEMPLATE = "http://127.0.0.1:8080/tile/{z}/{x}/{y}.png"` (было `10.0.2.2` —
   эмуляторный алиас; USB-девайс ходит на хост через `adb reverse`).
2. `adb reverse tcp:8080 tcp:8080`; проверка с девайса: `curl http://127.0.0.1:8080/tile/12/1180/1275.png` → 200.
3. Телеметрия: `adb logcat -s OsmTileEngine:V` — строка `renderer telemetry ...` раз в секунду,
   **только пока рисуются кадры** (рендер on-demand). HUD сверху экрана: fps (min с момента старта) / frame_ms / render_ms.
4. Жесты — `adb shell input swipe` (координаты для 1440×3040, центр x=720).

**Важно про чтение телеметрии:** все счётчики (`frames`, `visible/drawn/missing`, `uploads`,
`tile_requests`, `avg_*`) — **кумулятивные с момента старта процесса**. Мгновенные значения
за секунду = дельта между соседними строками; мгновенный render_ms = 
(frames₂·avg₂ − frames₁·avg₁)/(frames₂−frames₁). `plan_size/plan_cap` в телеметрии этой
сборки нет — есть `deferred/tile_requests/pruned/stale_skipped/active_deferred`.

## Старт приложения

- Surface → полный экран тайлов ≈ 1 с: к t+1 c `uploads=150`, к t+2 c `uploads=270`, весь вьюпорт заполнен (скриншот startup).
- `worst_cmd_ms=168.9 worst_cmd=SurfaceCreated` — единичный стартовый спайк (инициализация пайплайна).
- HUD после загрузки: **FPS 60 (min 43), frame 16.6 ms, render 12.9 ms**.

```
13:46:07.731 telemetry frames=50  avg_render=8.0ms  avg_fetch=6.2ms avg_decode=0.5ms avg_upload=0.4ms visible=3780 drawn=2731 missing=1049 uploads=150 tile_requests=326 ... worst_cmd_ms=168.9 worst_cmd=SurfaceCreated
13:46:08.738 telemetry frames=110 avg_render=12.4ms avg_fetch=6.2ms avg_decode=0.5ms avg_upload=0.5ms visible=8820 drawn=7771 missing=1049 uploads=270 tile_requests=326 ...
```

## Сценарий A — Idle 10 с

Телеметрия **молчит полностью** (0 строк за 11 с) — on-demand-рендер: без движения кадры не
рисуются, CPU/GPU не тратятся. Это ожидаемое поведение, зафиксировано как факт. HUD замирает
на последних значениях.

## Сценарий B — медленный pan 20 с (свайпы 600 px / 500 мс, паузы 300 мс)

| Метрика | Значение |
|---|---|
| FPS (дельта frames/с) | стабильно 60 |
| HUD | FPS 60 (min 43), frame 16.7 ms, render 15.0 ms |
| render_ms мгновенный | ~14.0 ms в начале → **~17.6 ms** к концу окна (кумулятивный avg полз 12.8→15.9) |
| avg_fetch (кумул.) | 6.5 → 4.1 ms (кэш прогревается) |
| avg_decode / avg_upload | 0.5 / 0.4 ms |
| uploads за сценарий | 408→510 (~6/с — почти всё уже в кэше/атласе) |
| tile_requests | 408→1153 |
| cam_latency / coalesced | 0.0 ms / 0; applied ≈ camera_recv (например 801/804) |
| worst_cmd | TileLoaded, до 1.9 ms |
| pruned / stale_skipped / load_failures | 0 / 0 / 0 |

Репрезентативные строки (первая/последняя):

```
13:47:36.845 telemetry frames=194  avg_render=12.8ms avg_fetch=6.5ms avg_decode=0.5ms avg_upload=0.4ms visible=15659 drawn=14610 missing=1049 uploads=408 tile_requests=408 camera_recv=48 applied=45 worst_cmd_ms=0.1 worst_cmd=TileLoaded cam_latency_ms=0.0
13:47:51.909 telemetry frames=1096 avg_render=15.9ms avg_fetch=4.1ms avg_decode=0.5ms avg_upload=0.4ms visible=88168 drawn=87119 missing=1049 uploads=510 tile_requests=1153 camera_recv=804 applied=801 worst_cmd_ms=0.0 worst_cmd=TileLoaded cam_latency_ms=0.0
```

## Сценарий C — быстрый pan/fling 20 с (свайпы 1400 px / 100 мс)

| Метрика | Значение |
|---|---|
| FPS | 60–62 (дельта frames/с) |
| HUD (середина сценария) | FPS 62 (min 43), frame 16.1 ms, render 16.1 ms |
| render_ms мгновенный | ~16.6 ms средний за всё окно (кумул. 15.9→16.2) — **весь бюджет кадра 60 Гц** |
| missing (кумул.) | 1049 → 8516; в пиковую секунду missing-дельта 2218 при drawn-дельте 1951 (**>50% вьюпорта — плейсхолдер**, на скриншоте — большая пустая область) |
| uploads | 513→721 (~13/с) |
| tile_requests | 1215→4036 (бёрсты до ~360/с) |
| stale_skipped / active_deferred | 1 / 7 (появляются) |
| worst_cmd | TileLoaded, до 6.8 ms |
| cam_latency / load_failures | 0.0 / 0 |

```
13:48:31.996 telemetry frames=1180 avg_render=15.9ms avg_fetch=4.0ms ... missing=1049 uploads=513 tile_requests=1215 ...
13:48:44.065 telemetry frames=1903 avg_render=16.2ms avg_fetch=2.6ms ... missing=4683 uploads=655 tile_requests=3573 worst_cmd_ms=6.8 worst_cmd=TileLoaded ...
13:48:48.080 telemetry frames=2143 avg_render=16.2ms avg_fetch=2.2ms ... missing=8516 uploads=721 tile_requests=4036 stale_skipped=1 active_deferred=7 ...
```

### gfxinfo framestats после сценария C (оговорка — см. ограничения)

`dumpsys gfxinfo yegor.cheprasov.osmsample framestats` (reset перед сценарием):
Total frames 942, **Janky 0 (0.00%)**, p50 5 ms, p90 6 ms, p95 7 ms, p99 8 ms,
GPU p50/p90/p95 2/2/2 ms, Missed Vsync 0, High input latency 0.
**Это метрики HWUI (View-иерархия: HUD-оверлеи), а НЕ wgpu-поверхности карты** — карта
рисуется на отдельном surface мимо HWUI, поэтому 0% jank здесь не характеризует рендер карты.

## Сценарий D — «холодная» подгрузка (12 свайпов 960 px / 100 мс в одну сторону)

Ключевое наблюдение: **во время непрерывного движения загрузка в атлас замирает** —
`uploads` стоит на 864 шесть секунд подряд, `drawn` (кумул.) плато 196066, missing-дельта
~4300–4400/с (≈100% новых тайлов вьюпорта — плейсхолдеры). Включаются механизмы шторм-контроля:
`pruned` 0→61, `stale_skipped` 2→300, `active_deferred` 11→434.

После остановки жестов бэклог дренится: `uploads` 864→1127 (~120/с), `deferred` скакнул
15375→22067, avg_fetch подрос 1.8→4.5 ms (реальные догрузки). Экран заполнился за ~2–3 с
после остановки. HUD после: **FPS 64 (min 30)** — минимум fps за сессию просел до 30 именно здесь.

```
13:49:36.625 telemetry frames=2754 avg_render=16.2ms avg_fetch=1.8ms ... drawn=196066 missing=17726 uploads=864 tile_requests=6726 started=6506 pruned=0  stale_skipped=4   active_deferred=23  ...
13:49:41.639 telemetry frames=3054 avg_render=16.3ms avg_fetch=1.8ms ... drawn=196087 missing=39507 uploads=868 tile_requests=8797 started=7832 pruned=55 stale_skipped=281 active_deferred=399 worst_cmd_ms=1.6 ...
13:49:44.670 telemetry frames=3222 avg_render=16.0ms avg_fetch=4.5ms ... drawn=202905 missing=44008 uploads=1127 deferred=22067 tile_requests=9121 started=8278 pruned=61 stale_skipped=300 active_deferred=434 ...
```

Примечание: камера уехала за границу покрытия (~38.8°E, вне Беларуси) — сервер и там отдаёт
200 (пустой PNG 103 байта), поэтому `load_failures=0`; на фазу шторма это не влияет
(шторм пришёлся на зону с данными).

## Сводка по сценариям

| Сценарий | FPS | render_ms (мгнов.) | avg_fetch | avg_decode | avg_upload | uploads/с | Плейсхолдеры |
|---|---|---|---|---|---|---|---|
| Старт | — | 8→12.4 (кумул.) | 6.2 | 0.5 | 0.4–0.5 | ~150/с | нет через ~1 с |
| Idle | нет кадров | — | — | — | — | 0 | нет |
| Slow pan | 60 | 14.0→17.6 | 6.5→4.1 | 0.5 | 0.4 | ~6 | нет |
| Fling | 60–62 | ~16.6 | 4.0→2.2 | 0.5–0.6 | 0.4 | ~13 | до >50% вьюпорта |
| Cold load | 47–60 (min 30) | ~16.2 | 1.8→4.5 | 0.7 | 0.5 | 0 в движении, ~120 после | ≈100% новых тайлов |

## Наблюдения (что проседает)

1. **Render — главный потребитель бюджета кадра.** Мгновенный render_ms при любом движении
   ~16–17.6 ms на поверхности 1440×2730 при z12 — на пределе/за пределом бюджета 16.6 ms @ 60 Hz.
   Fetch/decode/upload на его фоне дешёвые (≤ единиц ms в average). Это первая цель оптимизаций.
2. **Просадки минимального fps**: min 43 при обычном pan, min 30 при холодном шторме
   (HUD-минимум с момента старта; janky по HWUI нерелевантен — см. оговорку).
3. **Заморозка uploads во время движения** (поведение «speed upload in motion» из b4b604e/1b4f51b):
   при длинном непрерывном флинге экран деградирует до плейсхолдеров (missing ~4.4k/с), дренаж
   начинается только после остановки (~120 uploads/с). Компромисс скорость-кадра ↔ полнота картинки.
4. **Камерная латентность нулевая**: cam_latency 0.0 ms, coalesced 0, applied ≈ recv —
   входной тракт не является узким местом.
5. **Шторм-контроль работает**: pruned/stale_skipped/active_deferred растут только в сценарии D;
   request-storm из 1b4f51b не воспроизводится (tile_requests растёт умеренно, started ≈ requests).
6. **Idle действительно бесплатен** — ни одной строки телеметрии за 10 с покоя.

## Ограничения замера

- **Pinch-zoom не измерен** — `adb shell input` не умеет multitouch; зум-сценарии требуют
  scrcpy/инструментированного теста. Весь baseline — на z12.
- gfxinfo/framestats характеризует только HWUI-оверлей, не wgpu-поверхность карты.
- APK — debug-вариант (Kotlin-обёртка без минификации); Rust-движок — release. Возможен
  небольшой оверхед на JNI/View-стороне относительно release-APK.
- HUD/оверлеи сами по себе добавляют работу HWUI (учтено в 942 кадрах framestats).
- Кумулятивность телеметрии: средние в конце сессии инертны, мгновенные значения считать по дельтам.
- Девайс заряжался по USB во время замера (возможен чуть более высокий термальный потолок).
- Телеметрия появляется только при рисуемых кадрах — «тихие» секунды не означают отсутствие проблем,
  только отсутствие кадров.

## Сырые артефакты

Логи/скриншоты сценариев сняты в scratchpad сессии (slowpan.log / fling.log / coldload.log,
startup/slowpan/fling/coldload*.png) — репрезентативные строки перенесены в этот файл.
Полные логи при необходимости восстанавливаются повторным прогоном по шагам выше.
