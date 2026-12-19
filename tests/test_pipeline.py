import pickle                                                                                              # сохранение Pipeline

import numpy as np                                                                                         # проверка массивов

from train import FEATURE_COLUMNS, NUMERIC_COLUMNS                                                         # признаки проекта


def test_preprocessing(split_sample, trained_pipeline):
    _, _, test_data = split_sample                                                                         # тестовая выборка
    features = test_data[FEATURE_COLUMNS].copy()                                                           # признаки для преобразования
    features.loc[features.index[0], 'bedrooms'] = np.nan                                                   # пропуск в новых данных

    preprocessor = trained_pipeline.named_steps['prepare']                                                 # обученная предобработка
    imputer = preprocessor.named_transformers_['numbers'].named_steps['fill']                              # заполнение пропусков
    bedrooms_index = NUMERIC_COLUMNS.index('bedrooms')                                                     # позиция признака
    transformed = preprocessor.transform(features)                                                         # обработка признаков без fit

    assert imputer.statistics_[bedrooms_index] == 2.0                                                      # медиана train: 1 и 3
    assert transformed.shape == (len(features), 10)                                                        # семь числовых и три закодированных признака
    assert np.isfinite(transformed).all()                                                                  # отсутствие NaN и бесконечностей


def test_predictions(split_sample, trained_pipeline):
    _, _, test_data = split_sample                                                                         # тестовая выборка
    features = test_data[FEATURE_COLUMNS].copy()                                                           # исходные признаки
    features.loc[features.index[0], 'bedrooms'] = np.nan                                                   # пропуск в новых данных

    predictions = trained_pipeline.predict(features)                                                       # прогнозы цен

    assert predictions.shape == (len(features),)                                                           # один прогноз на строку
    assert np.isfinite(predictions).all()                                                                  # конечные значения
    assert (predictions > 0).all()                                                                         # положительные цены


def test_saved_pipeline(split_sample, trained_pipeline, tmp_path):
    _, _, test_data = split_sample                                                                         # тестовая выборка
    features = test_data[FEATURE_COLUMNS]                                                                  # признаки для проверки
    path = tmp_path / 'model.pkl'                                                                          # временный файл модели

    with path.open('wb') as file:                                                                          # открытие файла на запись
        pickle.dump(trained_pipeline, file)                                                                # сохранение Pipeline
    with path.open('rb') as file:                                                                          # открытие файла на чтение
        restored = pickle.load(file)                                                                       # загрузка Pipeline

    assert path.is_file()                                                                                  # наличие файла
    np.testing.assert_array_equal(restored.predict(features), trained_pipeline.predict(features))          # совпадение прогнозов
