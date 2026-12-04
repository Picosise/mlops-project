# ML/DL Ops

Индивидуальный проект по дисциплине ML/DL Ops.

## Описание проекта

Разработка воспроизводимого ML-пайплайна, обучение модели, контейнеризация, тестирование и анализ предсказаний.

## Источник данных

Данные хранятся в Yandex Object Storage:

- Bucket: `mlops26-course-bucket`
- Key: `prepared/listings.csv`

## Окружение

- Python 3.12
- Jupyter Notebook
- pandas
- scikit-learn
- boto3

## Настройка проекта

1. Создать виртуальное окружение.
2. Установить зависимости:

   `pip install -r requirements.txt`

3. Создать файл `.env` на основе `.env.example`.
4. Указать ключи доступа к S3.

## Структура проекта

- `.env.example` - шаблон настроек подключения.
- `.gitignore` - исключения для Git.
- `requirements.txt` - зависимости проекта.
- `README.md` - документация проекта.