# Реструктуризация: из плоского корня в пакеты

Дата: 2026-08-05

## Цель

В корне репозитория лежат 57 `.py` файлов одним списком. Найти нужный можно
только по памяти. Нужна структура, где каталог отвечает на вопрос «про что этот
код», а слои видны глазами.

## Что обнаружено при разборе

- Из 57 файлов **20 — черновые замеры** (`_speed.py`, `_sweep.py`, `_diag.py`,
  `_prof_turn.py`, …) и **7 — тесты**, лежащие мимо `tests/`. Почти половина
  корня это не архитектура.
- Настоящих модулей ~30, зависимости строго однонаправленные, циклов нет.
- Чекпоинты сохраняются как `state_dict` + скаляры и грузятся с
  `weights_only=True`. Путей модулей внутри нет, **переезд их не ломает**.
- Пути к данным в `settings.py` относительные (`data/…`), поэтому запуск из
  корня репозитория остаётся обязательным условием.

## Принцип

`deepstack/` — библиотека, оттуда ничего не запускается напрямую.
`scripts/` — всё, что запускается. Каталог верхнего уровня отвечает «код или
команда», подпакет — «про что».

## Раскладка

```
deepstack/
├── settings.py               правила игры, конфиг CFR, пути, устройство
├── cards/                    card_tools · evaluator · range_generator
├── solver/                   bet_sizing · tree_builder · terminal_equity
│                             lookahead · cfrd_gadget · resolving
│                             continual_resolving
├── native/                   cfr_bridge.py · cfr_solver.c/.h
│                             cfr_metal.m/.h · build.sh
├── buckets/                  bucketer · bucket_conversion
├── nets/                     net_builder · value_nn · next_round_value
│                             auxiliary_value
├── datagen/                  data_generation · batched_solver · batched_gen
│                             batched_flop_solver · batched_flop_gen
│                             batched_aux_gen · verify_samples
├── training/                 train · make_valid_split · plot_loss
├── play/                     player (был deepstack.py) · game_manager
│                             acpc_client
└── services/
    ├── bot/                  был bot_service/
    └── webui/                был web_ui/

scripts/                      все точки входа
bench/                        20 черновых замеров _*.py
tests/                        + 7 тестов из корня
data/  docs/
```

### Почему `native/` внутри пакета

`cfr_bridge.py` ищет `libcfr.dylib` рядом с собой через `__file__`. Держа
C-исходники, мост и собранную библиотеку в одном каталоге, мы не создаём ни
одного пути «наверх», который может разъехаться. Заодно команда сборки
переезжает из текста исключения в настоящий `build.sh`.

### Почему `deepstack.py` переименован

Имя файла столкнулось бы с именем пакета. Модуль содержит `DeepStackPlayer`,
поэтому становится `deepstack/play/player.py`.

### Почему `__init__.py` пустые

`settings` импортируют все подпакеты. Любой eager-импорт в `__init__.py`
создал бы цикл.

## Точки входа

Запускаемые модули превращаются в тонкие обёртки в `scripts/`:

| Было | Стало |
|---|---|
| `python bot_server.py` | `python scripts/run_bot_server.py` |
| `python web_server.py` | `python scripts/run_web_ui.py` |
| `python game_manager.py --mode human` | `python scripts/play.py --mode human` |
| `python acpc_client.py` | `python scripts/run_acpc_client.py` |
| `python deepstack.py` | `python scripts/play.py --mode human` |

Остальные `scripts/*.py` сохраняют имена и пути, внутри меняются только импорты.

## Как переезжаем

1. `git mv` для всего — история файлов сохраняется, `git log --follow` работает.
2. Импорты переписываются механически по карте «старое имя → новый путь»,
   строго по якорям `^import X`, `^from X import`, `^    import X`. Строки и
   комментарии не трогаются.
3. Полный прогон тестов.
4. `CLAUDE.md` и `README.md` — обновить команды и описание раскладки.

## Критерий приёмки

Базовый замер **до** переезда: `251 passed, 2 failed, 4 errors`.

Известные падения, существовавшие до работы:

- `test_cfr_iter_overrides.py::test_defaults_table_s3`
- `test_next_round_disk_cache.py::test_small_boards_not_persisted_by_default`
- `test_bucket_table.py::test_covariance` (error)
- `test_bucket_table.py::test_table_lookup` (error)
- `test_next_round_disk_cache.py::test_enumeration_persists_and_reloads` (error)
- `test_next_round_disk_cache.py::test_stale_centroids_fingerprint_forces_recompute` (error)

После переезда результат обязан совпасть один в один: те же 251 прошедших и те
же шесть падений. Любое новое падение — регрессия переезда.

## Границы

Только перемещение файлов и починка импортов. Логика не меняется, файлы не
режутся и не объединяются, поведение сохраняется. Иначе нельзя отличить
«сломал переездом» от «сломал попутной правкой».

Корневые ops-скрипты (`autosave.sh`, `trainloop.sh`, `flop_to_aux.sh`,
`aux_finalize.sh`) остаются на месте: они завязаны на боксы, их перенос — это
отдельный маленький шаг, не смешиваемый с этим.
