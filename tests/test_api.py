import pickle                                                            # сохранение тестового Pipeline

import pandas as pd                                                      # входная таблица модели
import pytest                                                            # фикстуры и сравнение чисел
from fastapi.testclient import TestClient                                # запросы без запуска сервера

import api                                                               # приложение из ДЗ1
from train import FEATURE_COLUMNS                                        # признаки модели


@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    path = tmp_path / 'model.pkl'                                        # временный файл модели
    with path.open('wb') as file:                                        # открытие файла
        pickle.dump(trained_pipeline, file)                              # тестовый Pipeline

    monkeypatch.setattr(api, 'MODEL_PATH', path)                         # подмена пути к модели
    with TestClient(api.app) as test_client:                             # запуск приложения в тесте
        yield test_client                                                # клиент для запросов


def test_predict(client, split_sample, trained_pipeline):
    _, _, test_data = split_sample                                       # тестовая выборка
    payload = test_data[FEATURE_COLUMNS].iloc[0].to_dict()               # корректный JSON
    payload['bedrooms'] = None                                           # допустимый пропуск

    features = pd.DataFrame([payload], columns=FEATURE_COLUMNS)          # признаки для прямого прогноза
    features['bedrooms'] = features['bedrooms'].astype(float)            # None в формате NaN
    expected = trained_pipeline.predict(features)[0]                     # ожидаемый прогноз

    response = client.post('/predict', json=payload)                     # запрос к API

    assert response.status_code == 200                                   # успешный ответ
    result = response.json()                                             # содержимое ответа
    assert result['currency'] == 'GBP'                                   # валюта прогноза
    assert result['predicted_price'] == pytest.approx(expected)          # совпадение с прямым прогнозом


def test_predict_invalid_input(client, split_sample):
    _, _, test_data = split_sample                                       # тестовая выборка
    payload = test_data[FEATURE_COLUMNS].iloc[0].to_dict()               # исходный JSON
    payload.pop('room_type')                                             # отсутствующий обязательный признак

    response = client.post('/predict', json=payload)                     # некорректный запрос

    assert response.status_code == 422                                   # ошибка проверки входных данных
