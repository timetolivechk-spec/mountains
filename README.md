# Горное озеро на рассвете — процедурный ultra-realistic ролик

2-минутный фильм о природе (2560×1440, 30 fps) и 10-секундный 4K-ролик, сделанные с Claude без скачанных 3D-ассетов: рельеф, лес (~782 тыс. елей), вода и небо построены процедурно в Blender 5.3 (Cycles), анимация и звук — на Python.

**Готовые видео** — в папке [`video/`](video/):

| Файл | Что это |
|---|---|
| `Gornoe_ozero_2min_v2_1440p.mp4` | **Финальная версия 2** — 121 с, реальные полевые записи природы, камера всё время в движении |
| `Gornoe_ozero_2min_v1_part1.mp4`, `…_part2.mp4` | Версия 1 (разрезана на 2 части по 60 с из-за лимита GitHub 100 МБ на файл) |
| `Gornoe_ozero_rassvet_4K.mp4` | Первый ролик: 10 с, 3840×2160 |

## Как это устроено

Гибридный пайплайн: на каждый план — **один** кадр из Cycles с дополнительными проходами, а движение камеры досчитывается в 2.5D по карте глубины. На 2 ядрах CPU без видеокарты полный покадровый рендер 3840 кадров занял бы недели; так он занимает ~2,5 часа.

1. **Рельеф** — `scripts/terrain.py` → `data/terrain.npz` (карта высот 1500×1500, вершина ~4600 м, озеро на высоте 0, цвета вершин, шероховатость).
2. **Лес** — `scripts/terrain2.py` → `data/trees2.npz` (точки рассадки по склону, высоте, линии леса, полянам).
3. **Сцена** — `scripts/build_scene2.py` → `blender/scene2.blend` (меш рельефа с материалами, 4 процедурные ели, Geometry Nodes `TreeScatter` — Instance on Points, вода, небо Multiple Scattering Sky, солнце, камера).
4. **Планы** — `scripts/shots.py`: 8 камер и положение солнца (от 1° до 10° над горизонтом).
5. **Опорные кадры** — `scripts/render2.py`: для каждого плана три прохода в `renders/hero/`:
   - `*_beauty.png` — изображение (Cycles, OIDN, AgX);
   - `*_data.png` — служебный: R = расстояние до камеры, G = высота точки, B = отражение рельефа в воде;
   - `*_sky.png` — только небо.
6. **Анимация** — `scripts/post3.py` (версия 2): обратная проекция по глубине с z-тестом, новое небо рассвета («пояс Венеры»), облака, туман как экспоненциальный по высоте слой у воды, вода (медленная зыбь + пятна ряби от ветра), птицы, свечение снега, грейдинг. Движение камеры — таблица `MOVES` (наезды, панорамы, слайдер, отъезды).
7. **Звук** — `scripts/audio3.py` → `audio/nature3.wav` → громкость приведена к −20 LUFS → `audio/nature3_norm.wav`.
8. **Склейка** — `scripts/assemble3.sh`: наплывы 1 с между планами, AAC 256 kbps.

### Запуск

Пути в скриптах абсолютные (`/home/claude/nature/…`) — при переносе замените на свои.

```sh
# распаковать сцену (GitHub не принимает файлы > 100 МБ)
xz -dk blender/scene2.blend.xz

python3 scripts/render2.py beauty 0 0 16 0,1,2,3,4,5,6,7 hero   # опорные кадры
python3 scripts/render2.py data   0 0 3  0,1,2,3,4,5,6,7 hero
python3 scripts/render2.py sky    0 0 16 0,1,2,3,4,5,6,7 hero
python3 scripts/post3.py 0 shots3/shot0.mp4            # один план (0…7), ~2,6–4,5 с на кадр
python3 scripts/post3.py 0 test/p0 1,8,15              # превью кадров на 1, 8, 15 с
python3 scripts/audio3.py
sh scripts/assemble3.sh
```

Зависимости: Blender 5.3 (или модуль `bpy`), Python 3 с `numpy`, `scipy`, `opencv-python`, FFmpeg.

## Структура

```
scripts/           рабочие скрипты (версия 1: post2.py, audio2.py, assemble.sh; версия 2: post3.py, audio3.py, assemble3.sh;
                   10-секундный ролик: build_scene.py, render.py, post.py, audio.py)
scripts/tests/     проверки направления неба/солнца, крупный план
scripts/old/       промежуточные версии аниматора
data/              карта высот и рассадка деревьев (.npz)
blender/           сцены .blend, сжатые xz
renders/hero/      опорные кадры 8 планов (beauty / data / sky)
renders/v0_10s/    кадры и проходы 10-секундного 4K-ролика
audio/             звуковые дорожки и спектрограммы
audio/sfx/         исходные полевые записи + лицензии
video/             готовые ролики; shots_v1/, shots_v2/ — планы по отдельности; v0_10s/ — сегменты 4K-ролика
previews/          контрольные кадры и листы сравнения по ходу работы
logs/              логи рендера
extras/galaxy/     отдельный кадр «Галактика доказательства»
docs/PLAN.md       план планов и этапов
```

## Звук: источники (CC0)

| Слой | Запись | Автор |
|---|---|---|
| Птичий хор | freesound.org/s/156826 | kvgarlic |
| Лес вдали, ветер в кронах, горная речка | BigSoundBank s1440, s1450, s2754 | Joseph Sardin |
| Ветер | freesound.org/s/217506 | felix.blume |
| Шорох воды | freesound.org/s/333987 | gluckose |
| Дятел | freesound.org/s/389304 | AlanCat |

Записи взяты из открытых проектов [Blanket](https://github.com/rafaelmardojai/blanket) и [MoodistMac](https://github.com/jsgrrchg/MoodistMac); подробности — в `audio/sfx/`. Плеск у берега синтезирован.

## Не вошло в репозиторий

- `scene.blend1`, `scene2.blend1` — автоматические резервные копии Blender (дубли сцен).
- `__pycache__`.
