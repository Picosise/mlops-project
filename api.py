import os                                           # переменные окружения
import pickle                                       # загрузка модели
from pathlib import Path                            # пути к файлам
from contextlib import asynccontextmanager          # запуск приложения

import pandas as pd                                              # входная таблица
from fastapi import FastAPI                                      # веб-приложение
from pydantic import BaseModel, ConfigDict, FiniteFloat          # проверка JSON

MODEL_PATH = Path(os.getenv('MODEL_PATH', 'model.pkl'))                                      # путь к модели
FEATURE_COLUMNS = [
    'accommodates', 'bedrooms', 'beds', 'bathrooms', 'minimum_nights',
    'latitude', 'longitude', 'room_type', 'property_type', 'neighbourhood_cleansed'
]                                                                                            # входные признаки


class ListingInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)          # строгая проверка полей
    accommodates: FiniteFloat                                       # количество гостей
    bedrooms: FiniteFloat | None                                    # количество спален
    beds: FiniteFloat | None                                        # количество кроватей
    bathrooms: FiniteFloat | None                                   # количество ванных
    minimum_nights: FiniteFloat | None                              # минимальный срок аренды
    latitude: FiniteFloat                                           # широта
    longitude: FiniteFloat                                          # долгота
    room_type: str                                                  # тип помещения
    property_type: str                                              # тип недвижимости
    neighbourhood_cleansed: str                                     # район


class PredictionOutput(BaseModel):
    predicted_price: float                  # прогноз цены
    currency: str                           # валюта


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open('rb') as file:                                         # открытие артефакта
        app.state.model = pickle.load(file)                                     # готовый Pipeline
    if list(app.state.model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError('Признаки модели не совпадают со схемой API')          # проверка совместимости
    print('Pipeline загружен:', MODEL_PATH)                                     # статус загрузки
    yield                                                                       # работа сервиса


app = FastAPI(title='Airbnb Price API', lifespan=lifespan)          # приложение


@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': hasattr(app.state, 'model')}          # статус сервиса


@app.post('/predict', response_model=PredictionOutput)
def predict(data: ListingInput):
    frame = pd.DataFrame([data.model_dump()], columns=FEATURE_COLUMNS)                      # исходные признаки
    for column in FEATURE_COLUMNS[:7]:
        frame[column] = pd.to_numeric(frame[column], errors='raise').astype(float)          # числовые признаки и NaN
    prediction = app.state.model.predict(frame)                                             # прогноз без обучения
    return {'predicted_price': float(prediction[0]), 'currency': 'GBP'}                     # ответ JSON
