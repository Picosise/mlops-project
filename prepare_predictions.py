from pathlib import Path                                                                                        # папка для результатов
import pandas as pd                                                                                             # таблицы предсказаний
from dotenv import load_dotenv                                                                                  # настройки S3

from train import read_s3_csv, split_data, build_pipeline, FEATURE_COLUMNS                                      # функции из ДЗ1


def main():
    load_dotenv()                                                                                               # загрузка настроек S3
    df = read_s3_csv()                                                                                          # исходная таблица
    train, validation, test = split_data(df)                                                                    # разделение по трём датам

    pipeline = build_pipeline()                                                                                 # модель с глубиной 8 из ДЗ1
    pipeline.fit(train[FEATURE_COLUMNS], train['price'])                                                        # обучение только на train

    folder = Path(__file__).resolve().parent / 'predictions'                                                    # каталог локальных CSV
    folder.mkdir(exist_ok=True)                                                                                 # создание каталога
    for name, data in [('reference', validation), ('current', test)]:                                           # июнь и сентябрь
        prices = pipeline.predict(data[FEATURE_COLUMNS])                                                        # прогнозы без повторного обучения
        result = pd.DataFrame({'predicted_price': prices})                                                      # только прогнозируемая цена
        path = folder / f'{name}.csv'                                                                           # имя CSV
        result.to_csv(path, index=False)                                                                        # сохранение прогнозов
        print(f'{path.name}: {len(result)} строк, среднее {result["predicted_price"].mean():.2f} GBP')          # проверка результата


if __name__ == '__main__':
    main()                                                                                                      # подготовка файлов для дашборда
