# Загрузка на YouTube: что вставлять

## Название (до 100 символов)
```
Guess the Animal Sound! 🐮🐶🐱 Fun Animal Quiz for Kids #shorts
```
Запасные варианты для A/B-теста (в Studio есть функция «Test & compare»):
- `Who Is This Animal? 🤔 Guess by the Shadow! | Animal Sounds for Toddlers`
- `Can You Guess All 6 Animals? 🐷🐑🦆 Animal Sounds Quiz`

## Описание
```
Can you guess the animal by its shadow? 🤔
Count 3-2-1, shout the answer, and hear what each animal says!

🐮 Cow – Moo!
🐶 Dog – Woof woof!
🐱 Cat – Meow!
🦆 Duck – Quack quack!
🐷 Pig – Oink oink!
🐑 Sheep – Baa!

A fun learning game for toddlers and preschoolers: learn farm animals, animal sounds and first English words.

#shorts #animalsounds #kidslearning #toddlers #guesstheanimal #farmanimals
```

## Теги
```
animal sounds, guess the animal, animal sounds for kids, farm animals, animal quiz,
kids learning, toddler learning, preschool, learn animals, cow moo, dog woof,
cat meow, duck quack, pig oink, sheep baa, shorts for kids, educational video
```

## Настройки в YouTube Studio
| Поле | Значение | Почему |
|---|---|---|
| Audience | **Yes, it's made for kids** | Обязательно по закону COPPA для контента для детей. За неверную отметку YouTube может наложить санкции на канал |
| Category | Education | |
| Video language | English | |
| Captions | загрузить `build/captions_en.srt` | Субтитры для тех, кто смотрит без звука, плюс поиск |
| Altered or synthetic content | **No** | Отмечать нужно реалистичный синтетический контент (настоящие люди, события, места). Мультяшная анимация под это не подпадает. Голос — синтетический TTS, но он не выдаёт себя за реального человека |
| Thumbnail | `build/thumbnail.png` (в Shorts обложку выбирают из кадров ролика в мобильном приложении) | |

> Учтите: у видео «Made for kids» **отключены комментарии**, нет персонализированной рекламы и колокольчика уведомлений. Поэтому в ролике нет призыва «пишите в комментариях»: вместо него петля и «Play again!».

## Советы по продвижению
1. Публикуйте серию: тот же код подходит для «Guess the Animal 2» (жираф, лев, слон...). Достаточно добавить животных в `kidsvideo/characters.py` и строки в `script.json`. Серии растят канал лучше одиночных роликов.
2. Регулярность: 3–5 Shorts в неделю в одно и то же время.
3. Соберите плейлист «Guess the Animal», он поднимает время просмотра.
4. Через 48 часов смотрите в Analytics на **Viewed vs. swiped away**. Если листают больше 30 %, усиливайте первую секунду (например, начинайте сразу с силуэта).
