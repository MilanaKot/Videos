# Guess the Animal Sound!: генератор детского видео для YouTube Shorts

Код целиком собирает готовый вертикальный ролик 1080×1920 (~50 с): рисует персонажей, синтезирует звуки животных и музыку, озвучивает текст нейронным голосом, монтирует и кодирует в MP4 под требования YouTube. Внешних картинок и музыки нет, всё генерируется кодом, поэтому проблем с авторскими правами и Content ID не будет.

- Раскадровка: [STORYBOARD.md](STORYBOARD.md)
- Что писать при загрузке на YouTube: [youtube/metadata.md](youtube/metadata.md)

![storyboard](docs/storyboard.png)

## Быстрый старт

Нужны **Python 3.10+** и **ffmpeg**.

```bash
# 1. ffmpeg
#   Windows:  winget install ffmpeg
#   macOS:    brew install ffmpeg
#   Linux:    sudo apt install ffmpeg

# 2. зависимости
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. собрать видео (нужен интернет для голоса)
python make_video.py
```

Результат появится в папке `build/`:

| Файл | Что это |
|---|---|
| `guess_the_animal.mp4` | готовое видео для загрузки |
| `captions_en.srt` | английские субтитры для YouTube Studio |
| `storyboard.png` | раскадровка из реальных кадров |
| `thumbnail.png` | кадр для обложки |

Другие режимы:
```bash
python make_video.py --storyboard   # только раскадровка и обложка (несколько секунд)
python make_video.py --preview      # быстрая черновая сборка, 15 кадров/с
```

## Как менять ролик

**Тексты, порядок животных, цвета:** в [`script.json`](script.json). Тайминги пересчитываются сами по длине фраз.

**Голос:** `script.json → voice.edge_voice`. Детский голос по умолчанию: `en-US-AnaNeural`. Другие варианты: `en-US-JennyNeural`, `en-GB-MaisieNeural` (детский британский). Список всех голосов: `edge-tts --list-voices`.

**Свой голос:** запишите фразу в WAV и положите в `assets/voice/<ключ>.wav`. Ключ печатается при сборке, например `who_is_this_666ccd`.

**Настоящие звуки животных:** звуки синтезируются кодом, это мультяшные приближения. Если хотите реалистичнее, положите записи в `assets/sounds/cow.wav`, `dog.wav`, `cat.wav`, `duck.wav`, `pig.wav`, `sheep.wav`, и они заменят синтез. Берите только записи с лицензией CC0 / public domain (например, с freesound.org с фильтром CC0).

**Новые животные:** добавьте функцию `draw_<animal>` в `kidsvideo/characters.py` (по образцу существующих), звук в `kidsvideo/audio.py` (или WAV в `assets/sounds/`) и строку в `script.json`.

## Устройство кода

```
make_video.py            точка входа: сборка, рендер кадров в ffmpeg, субтитры, раскадровка
script.json              сценарий: реплики, животные, цвета
kidsvideo/characters.py  рисование 6 животных (3 позы: обычная / моргает / говорит) + силуэты
kidsvideo/scenes.py      композиция кадра: фон с лучами, холм, надписи, отсчёт, вспышки, конфетти
kidsvideo/timeline.py    расчёт таймингов по длине голоса и сведение звука
kidsvideo/audio.py       синтез звуков животных, музыки и эффектов, приглушение музыки под голос
kidsvideo/tts.py         озвучка (edge-tts, запасной вариант espeak-ng) с кешем
assets/fonts/            шрифт Fredoka (лицензия SIL OFL, можно использовать в коммерческих видео)
```

Технические параметры выхода: H.264 High, yuv420p, 30 кадров/с, AAC 192 кбит/с, громкость нормализована к −14 LUFS (стандарт YouTube), `faststart`.

Рендер занимает примерно 1,5–3 минуты на 4-ядерном компьютере.
