# Research State: Android tile rendering & scroll performance

Slug: android-tile-perf
Status: done
Started: 2026-08-12

## Scope
- Topic: Полный аудит производительности рендеринга тайлов и скролла на Android (osm-tile-core, ветка implementation_android_renderer). Общий аудит: FPS при скролле/зуме, рывки/фризы, скорость появления тайлов, просадка при плотном контенте (города — много геометрии/фич в тайле).
- Context: На ПК (RTX 3070) всё работает хорошо; на Android — проблемы. Пользователь хочет структурированный список проблем, отсортированный по влиянию на производительность, с краткими пояснениями. Интерес к алгоритмам из AAA-игр (aggressive culling with prediction / predictive prefetch) и практикам других картографических движков (MapLibre, Mapbox, Tangram, Google Maps, organic maps и т.п.).
- Constraints: Rust workspace, wgpu 30.0.0, lyon 1.0.19, mvt-reader, uniffi 0.31.1 + jni (Android bridge). Новые зависимости — только с одобрения пользователя. Android-only (iOS вне скоупа).

## Expert Tracks
- [x] Codebase — done (полный отчёт вошёл в финальный report)
- [x] Web — done
- [x] Docs — done
- [x] Dependencies — skipped: не оцениваем новые зависимости, аудит алгоритмов/рендеринга
- [x] Architecture — skipped: перф-аудит, не границы модулей

## Findings

### Web track (done) — key points
- MapLibre Native: 4 worker-потока на Style, парсинг/тесселяция/GL-буферы off-thread (Actor framework); GeometryTileWorker — state machine с coalescing (T2).
- Prefetch у MapLibre = только zoom-delta (низкий зум сначала, default delta 4); motion-vector/velocity prefetch НЕ реализован ни в одном open-source движке (issue maplibre-gl-js#116) — game-практика (predictive streaming по вектору камеры) — незанятая ниша/differentiator.
- Parent/child fallback: стандарт (Mapbox), но признан несовершенным (mapbox-gl-js#6768).
- Distance-based LOD у maplibre-native: setTileLodMinRadius/Scale/PitchThreshold (T3, single-source).
- Tiled GPU (Mali ~16x16px, Adreno ~256K bins): TBDR убирает overdraw для opaque, но blending/discard/sample-mask отключают HSR; partial redraw/dirty-rect контр-продуктивен на tiled GPU (ARM T2).
- Vulkan TBR best practices (Khronos T1/T2): LOAD_OP_CLEAR/DONT_CARE (не LOAD), STORE_OP_DONT_CARE, transient+lazily-allocated depth, узкие barriers (не ALL_GRAPHICS), depth write для HSR, mediump в шейдерах, позиции отдельно от атрибутов (binning bandwidth).
- wgpu Android: staging-buffer лишний на unified memory (#3698 open); PipelineCache API добавлен специально для Android (#5293) — проверить используем ли; vkQueueSubmit stall regression (#5756, unresolved); uploads схлопываются в render-thread submit → frame drops при конкурентной загрузке (#5525); у мобильных GPU часто нет transfer-only queues → многопоточная загрузка даёт меньше, чем на десктопе (verbatim wgpu authors).
- Android Frame Pacing (Swappy/AGDK) НЕ интегрирован в wgpu из коробки; Thermal API для проактивной реакции на троттлинг (T2).
- Game-алгоритмы: two-phase occlusion culling, HLOD (агрегация мелкой геометрии городов в batched-меши на средних зумах), geometry clipmaps (~tile cache аналог), tiered streaming budgets per frame (critical→visible→predicted), streaming-thrash ловушка (агрессивная эвикция + быстрый scroll = постоянная перезагрузка = рывки).
- Per-frame time-slicing budget у карт-движков НЕ подтверждён T1/T2 — карты решают через off-thread parsing + progressive LOD (открытый вопрос).
- Gaps: drape_frontend/Tangram детали не добыты; wgpu 30 changelog vs issues не проверен (docs-трек); maplibrary.org проценты — T4, не использовать как факт.

### Docs track (done) — key points
- PresentMode (wgpu 30, T1): единственный гарантированный на Android — Fifo (или AutoVsync/AutoNoVsync с fallback); Mailbox/Immediate/FifoRelaxed НЕ гарантированы на Adreno/Mali и «will crash if unsupported». Проверить, что код не жёстко просит не-Fifo.
- Queue::write_buffer на native: КАЖДЫЙ вызов = новая staging-аллокация, освобождается после следующего submit (verbatim docs). Официальная рекомендация для частых мелких апдейтов — StagingBelt или свои mapped buffers. write_buffer_with выигрывает только на больших данных.
- PipelineCache: работает ТОЛЬКО на Vulkan backend; per-device (pipeline_cache_key), нужен свой persistence lifecycle (atomic write). На GLES не работает вовсе.
- Limits: GLES/downlevel tier → max_texture_dimension_2d = 2048 (vs 8192 default); texture_array_layers = 256 в обоих. Критично для texture-array instanced raster pass (2a426a9), если на устройстве GLES fallback.
- wgpu 28.0.1 фикс «crash on some Mali drivers» — уже в 30.0.0. Changelog зафетчен усечённо (gap).
- lyon: tolerance default 0.1 — прямой рычаг LOD (больше tolerance → меньше вершин); FillOptions.handle_intersections=true по умолчанию — fast path если отключить для гарантированно-простой геометрии (риск паники при самопересечениях); встроенной полигон-симплификации (Douglas-Peucker) в lyon НЕТ — только flattening кривых.
- winit Android: surface требует пересоздания в resumed() (issue #3699, PR #3765 — не проверено вошёл ли в 0.30.13); Choreographer/Swappy интеграции в winit/android-activity НЕТ документированной — frame pacing только через Vulkan presentation engine.
- uniffi 0.31: каждый вызов сериализуется в byte-buffer (осознанный дизайн, «simple but slow»); ConcurrentHandleMap локи; частые мелкие per-frame вызовы через границу — накопительный overhead.
- jni-rs: Region calls предпочтительнее Get/ReleaseByteArrayElements; direct ByteBuffer для native-читаемых данных; jni-rs известен лишними Vec-аллокациями на вызов (issue #252, 2×-10× медленнее прямого Java; фикс-статус в 0.21 не проверен; latest 0.22.4).
