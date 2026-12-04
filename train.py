import json                       # отчёт о метриках
import os                         # переменные окружения
import pickle                     # сохранение модели
from pathlib import Path          # пути к файлам

import boto3                                                                           # работа с S3
import numpy as np                                                                     # числовые операции
import pandas as pd                                                                    # работа с таблицами
import sklearn                                                                         # версия библиотеки
from sklearn.compose import ColumnTransformer                                          # обработка групп признаков
from sklearn.impute import SimpleImputer                                               # заполнение пропусков
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score          # метрики регрессии
from sklearn.pipeline import Pipeline                                                  # единый пайплайн
from sklearn.preprocessing import OneHotEncoder, StandardScaler                        # обработка признаков
from sklearn.tree import DecisionTreeRegressor                                         # дерево решений

SEED = 42                                                                                                               # воспроизводимость
NUMERIC_COLUMNS = ['accommodates', 'bedrooms', 'beds', 'bathrooms', 'minimum_nights', 'latitude', 'longitude']          # числовые признаки
CATEGORY_COLUMNS = ['room_type', 'property_type', 'neighbourhood_cleansed']                                             # категориальные признаки
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORY_COLUMNS                                                                    # входные признаки
MODEL_PATH = Path(os.getenv('MODEL_PATH', 'model.pkl'))                                                                 # путь к модели


def read_s3_csv():
    required = ['AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'S3_BUCKET', 'S3_KEY']            # обязательные настройки
    missing = [key for key in required if not os.getenv(key)]                                   # отсутствующие настройки
    if missing:
        raise ValueError('Не заданы переменные: ' + ', '.join(missing))                         # проверка настроек
    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL', 'https://storage.yandexcloud.net'),
        region_name=os.getenv('AWS_DEFAULT_REGION', 'ru-central1')
    )                                                                                           # клиент S3
    response = s3.get_object(Bucket=os.environ['S3_BUCKET'], Key=os.environ['S3_KEY'])          # получение объекта
    with response['Body'] as body:                                                              # содержимое CSV
        return pd.read_csv(body, low_memory=False)                                              # исходная таблица


def split_data(df):
    data = df.drop_duplicates().reset_index(drop=True).copy()                                 # удаление полных повторов
    data = data[np.isfinite(data['price']) & (data['price'] > 0)].copy()                      # корректные цены
    assert not data.duplicated(['listing_id', 'snapshot_date']).any()                         # уникальность объявления на дату
    data['snapshot_date'] = pd.to_datetime(data['snapshot_date'], format='%Y-%m-%d')          # даты сбора
    dates = pd.to_datetime(['2026-03-21', '2026-06-19', '2026-09-17'])                        # даты выборок
    assert set(data['snapshot_date']) == set(dates)                                           # проверка дат
    train = data[data['snapshot_date'] == dates[0]].copy()                                    # март
    validation = data[data['snapshot_date'] == dates[1]].copy()                               # июнь
    test = data[data['snapshot_date'] == dates[2]].copy()                                     # сентябрь
    assert min(len(train), len(validation), len(test)) >= 2                                   # непустые выборки
    return train, validation, test                                                            # готовые выборки


def build_pipeline():
    numeric_pipeline = Pipeline([                                                                      # числовая обработка
        ('fill', SimpleImputer(strategy='median')),                                                    # заполнение медианой
        ('scale', StandardScaler())                                                                    # масштабирование
    ])
    category_pipeline = Pipeline([                                                                     # категориальная обработка
        ('encode', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False))          # кодирование
    ])
    preprocessor = ColumnTransformer([                                                                 # объединение преобразований
        ('numbers', numeric_pipeline, NUMERIC_COLUMNS),                                                # числовые признаки
        ('category', category_pipeline, CATEGORY_COLUMNS)                                              # категориальные признаки
    ], remainder='drop')
    return Pipeline([                                                                                  # единый пайплайн
        ('prepare', preprocessor),                                                                     # подготовка признаков
        ('model', DecisionTreeRegressor(max_depth=8, random_state=SEED))                               # выбранная модель
    ])


def evaluate(pipeline, data):
    prediction = pipeline.predict(data[FEATURE_COLUMNS])                              # прогноз цен
    answers = data['price']                                                           # фактические цены
    assert len(prediction) == len(answers) and np.isfinite(prediction).all()          # проверка прогнозов
    return {                                                                          # метрики регрессии
        'MAE': float(mean_absolute_error(answers, prediction)),
        'RMSE': float(np.sqrt(mean_squared_error(answers, prediction))),
        'R2': float(r2_score(answers, prediction))
    }


def main():
    print('scikit-learn:', sklearn.__version__)                                          # версия sklearn
    df = read_s3_csv()                                                                   # загрузка из S3
    train, validation, test = split_data(df)                                             # разделение данных
    print('Train / validation / test:', len(train), len(validation), len(test))          # размеры выборок
    pipeline = build_pipeline()                                                          # создание пайплайна
    pipeline.fit(train[FEATURE_COLUMNS], train['price'])                                 # обучение только на train
    report = {                                                                           # результаты обучения
        'train_rows': len(train),
        'validation_rows': len(validation),
        'test_rows': len(test),
        'validation': evaluate(pipeline, validation),
        'test': evaluate(pipeline, test)
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)                                 # каталог артефактов
    with MODEL_PATH.open('wb') as file:                                                  # открытие файла
        pickle.dump(pipeline, file)                                                      # сохранение пайплайна
    metrics_path = MODEL_PATH.with_name('metrics.json')                                  # путь к отчёту
    metrics_path.write_text(json.dumps(report, indent=2), encoding='utf-8')              # сохранение метрик
    print(json.dumps(report, indent=2))                                                  # вывод метрик
    print('Модель сохранена:', MODEL_PATH)                                               # путь к артефакту


if __name__ == '__main__':
    main()                          # запуск обучения
