from pathlib import Path                                                                                                                                                                                              # пути к CSV
import numpy as np                                                                                                                                                                                                    # интервалы и проверка чисел
import pandas as pd                                                                                                                                                                                                   # работа с таблицами
import streamlit as st                                                                                                                                                                                                # интерфейс дашборда

st.set_page_config(page_title='Airbnb London | Прогнозы', layout='wide')                                                                                                                                              # настройки страницы
st.title('Дашборд прогнозов стоимости жилья')                                                                                                                                                                         # заголовок
st.caption('Airbnb, Лондон. Сравнение распределений прогнозируемых цен за ночь в GBP.')                                                                                                                               # единицы измерения

root = Path(__file__).resolve().parent                                                                                                                                                                                # папка проекта
st.subheader('Выбор данных')                                                                                                                                                                                          # раздел загрузки
left, right = st.columns(2)                                                                                                                                                                                           # две выборки
reference_file = left.file_uploader('Базовая выборка (CSV)', type=['csv'], key='reference')                                                                                                                           # загрузка базовой выборки
current_file = right.file_uploader('Новая выборка (CSV)', type=['csv'], key='current')                                                                                                                                # загрузка новой выборки
st.caption('Ожидаемый столбец в обоих файлах: predicted_price. Файлы должны содержать цены в GBP.')                                                                                                                   # формат CSV


def load_predictions(uploaded, name):
    local = root / 'predictions' / f'{name}.csv'                                                                                                                                                                      # файл реальных прогнозов
    demo = root / 'examples' / f'{name}.csv'                                                                                                                                                                          # учебный пример
    if uploaded is not None:
        source, label = uploaded, f'Загруженный файл: {uploaded.name}'                                                                                                                                                # пользовательский CSV
    elif local.is_file():
        source, label = local, f'Локальный файл: predictions/{name}.csv'                                                                                                                                              # реальные прогнозы
    else:
        source, label = demo, 'Синтетический пример'                                                                                                                                                                  # демонстрация без S3

    data = pd.read_csv(source)                                                                                                                                                                                        # чтение CSV
    if 'predicted_price' not in data.columns:
        raise ValueError('В CSV отсутствует столбец predicted_price.')
    if data.empty:
        raise ValueError('CSV не содержит строк.')

    prices = pd.to_numeric(data['predicted_price'], errors='coerce')                                                                                                                                                  # преобразование цен в числа
    if not np.isfinite(prices.to_numpy(dtype=float)).all():
        raise ValueError('В predicted_price есть пропуски или некорректные значения.')
    return prices, label                                                                                                                                                                                              # готовые прогнозы и источник


try:
    reference, reference_label = load_predictions(reference_file, 'reference')                                                                                                                                        # базовые прогнозы
    current, current_label = load_predictions(current_file, 'current')                                                                                                                                                # новые прогнозы
except (ValueError, OSError, UnicodeError) as error:
    st.error(f'Не удалось загрузить данные: {error}')                                                                                                                                                                 # ошибка чтения
    st.stop()                                                                                                                                                                                                         # остановка расчётов

left.caption(reference_label)                                                                                                                                                                                         # источник базовой выборки
right.caption(current_label)                                                                                                                                                                                          # источник новой выборки
if 'Синтетический' in reference_label or 'Синтетический' in current_label:
    st.info('Одна или обе выборки содержат синтетические данные для демонстрации.')                                                                                                                                   # предупреждение о примере

st.subheader('Основные показатели')                                                                                                                                                                                   # раздел метрик
c1, c2, c3, c4 = st.columns(4)                                                                                                                                                                                        # четыре показателя
c1.metric('Объектов: базовая', len(reference))                                                                                                                                                                        # объекты базовой выборки
c2.metric('Объектов: новая', len(current))                                                                                                                                                                            # объекты новой выборки
c3.metric('Средняя цена: базовая', f'{reference.mean():,.2f} GBP')                                                                                                                                                    # среднее базовой выборки
c4.metric('Средняя цена: новая', f'{current.mean():,.2f} GBP', f'{current.mean() - reference.mean():+.2f} GBP', delta_color='off')                                                                                    # среднее и разница

summary = pd.DataFrame({'Базовая': reference.describe(percentiles=[.25, .5, .75, .9]), 'Новая': current.describe(percentiles=[.25, .5, .75, .9])})                                                                    # описательная статистика
summary = summary.rename(index={'count': 'Количество', 'mean': 'Среднее', 'std': 'Стандартное отклонение', 'min': 'Минимум', '25%': 'P25', '50%': 'Медиана', '75%': 'P75', '90%': 'P90', 'max': 'Максимум'})          # названия строк
st.dataframe(summary.round(2))                                                                                                                                                                                        # таблица статистик

st.subheader('Распределение прогнозируемых цен')                                                                                                                                                                      # первый график
all_prices = pd.concat([reference, current], ignore_index=True)                                                                                                                                                       # общий диапазон цен
low, high = float(all_prices.min()), float(all_prices.max())                                                                                                                                                          # границы диапазона
if low == high:
    low, high = low - 0.5, high + 0.5                                                                                                                                                                                 # случай одинаковых цен

upper = float(all_prices.quantile(0.95))                                                                                                                                                                              # 95-й перцентиль
if upper <= low:                                                                                                                                                                                                      # проверка границы
    upper = high                                                                                                                                                                                                      # верхняя граница
bins = np.append(np.linspace(low, upper, 16), np.inf)                                                                                                                                                                 # общие интервалы цен
hist = pd.DataFrame({                                                                                                                                                                                                 # доли прогнозов в одинаковых интервалах
    'Базовая': pd.cut(reference, bins, include_lowest=True).value_counts(normalize=True, sort=False) * 100,
    'Новая': pd.cut(current, bins, include_lowest=True).value_counts(normalize=True, sort=False) * 100
})
hist.index = bins[:-1].round(2)                                                                                                                                                                                       # нижние границы интервалов в числовом порядке
st.bar_chart(hist, stack=False, x_label='Нижняя граница интервала, GBP', y_label='Доля объектов, %')                                                                                                                  # сравнение распределений
st.caption('Используем доли, чтобы сравнивать выборки разного размера на одинаковой шкале.')                                                                                                                          # объяснение графика
st.caption('Последний интервал включает цены выше выбранной верхней границы.')

st.subheader('Сравнение среднего, медианы и P90')                                                                                                                                                                     # второй график
st.bar_chart(summary.loc[['Среднее', 'Медиана', 'P90']], stack=False, y_label='Цена, GBP')                                                                                                                            # сравнение статистик

difference = current.mean() - reference.mean()                                                                                                                                                                        # изменение средней цены
st.write(f'Разница средних (новая минус базовая): {difference:+.2f} GBP.')                                                                                                                                            # результат сравнения
st.caption('Сдвиг распределения сам по себе не доказывает ухудшение качества модели. Для оценки MAE, RMSE и R² нужны фактические цены.')                                                                              # ограничение анализа
