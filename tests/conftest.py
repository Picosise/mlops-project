import numpy as np                                                                                                                                                                                                       # числовые пропуски
import pandas as pd                                                                                                                                                                                                      # работа с таблицами
import pytest                                                                                                                                                                                                            # фикстуры

from train import FEATURE_COLUMNS, split_data, build_pipeline                                                                                                                                                            # функции из ДЗ1


@pytest.fixture
def sample_data():
    data = pd.DataFrame({                                                                                                                                                                                                # небольшой набор объявлений
        'listing_id': [1, 2, 3, 4, 5, 6, 7],                                                                                                                                                                             # идентификаторы объявлений
        'snapshot_date': ['2026-03-21'] * 3 + ['2026-06-19'] * 2 + ['2026-09-17'] * 2,                                                                                                                                   # три даты сбора
        'price': [100.0, 130.0, 180.0, 120.0, 160.0, 110.0, 170.0],                                                                                                                                                      # цены в GBP
        'accommodates': [2, 3, 4, 2, 4, 2, 4],                                                                                                                                                                           # количество гостей
        'bedrooms': [1.0, np.nan, 3.0, 1.0, 2.0, 1.0, 3.0],                                                                                                                                                              # спальни с пропуском
        'beds': [1.0, 2.0, 3.0, 1.0, 2.0, 1.0, 3.0],                                                                                                                                                                     # количество кроватей
        'bathrooms': [1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],                                                                                                                                                                # количество ванных
        'minimum_nights': [2, 3, 2, 1, 2, 2, 3],                                                                                                                                                                         # минимум ночей
        'latitude': [51.50, 51.51, 51.52, 51.50, 51.51, 51.50, 51.52],                                                                                                                                                   # широта
        'longitude': [-0.12, -0.13, -0.14, -0.12, -0.13, -0.12, -0.14],                                                                                                                                                  # долгота
        'room_type': ['Private room', 'Entire home/apt', 'Entire home/apt', 'Private room', 'Entire home/apt', 'Private room', 'Entire home/apt'],                                                                       # тип помещения
        'property_type': ['Private room in rental unit', 'Entire rental unit', 'Entire rental unit', 'Private room in rental unit', 'Entire rental unit', 'Private room in rental unit', 'Entire rental unit'],          # тип недвижимости
        'neighbourhood_cleansed': ['Camden', 'Camden', 'Westminster', 'Camden', 'Westminster', 'Camden', 'Westminster']                                                                                                  # район
    })

    duplicate = data.iloc[[0]].copy()                                                                                                                                                                                    # точный повтор
    zero_price = data.iloc[[1]].assign(listing_id=8, price=0.0)                                                                                                                                                          # нулевая цена
    missing_price = data.iloc[[2]].assign(listing_id=9, price=np.nan)                                                                                                                                                    # пропуск цены
    return pd.concat([data, duplicate, zero_price, missing_price], ignore_index=True)                                                                                                                                    # 10 исходных строк


@pytest.fixture
def split_sample(sample_data):
    return split_data(sample_data)                                                                                                                                                                                       # train, validation и test


@pytest.fixture
def trained_pipeline(split_sample):
    train_data, _, _ = split_sample                                                                                                                                                                                      # обучающая выборка
    pipeline = build_pipeline()                                                                                                                                                                                          # Pipeline из проекта
    pipeline.fit(train_data[FEATURE_COLUMNS], train_data['price'])                                                                                                                                                       # обучение на трёх строках
    return pipeline                                                                                                                                                                                                      # готовая модель
