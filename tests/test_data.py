from io import BytesIO                                                                       # содержимое CSV в памяти
from unittest.mock import Mock                                                               # подмена S3-клиента

import pandas as pd                                                                          # сравнение таблиц

import train                                                                                 # модуль подготовки данных


def test_read_s3_csv(sample_data, monkeypatch):
    csv_bytes = sample_data.to_csv(index=False).encode('utf-8')                              # искусственный CSV
    s3 = Mock()                                                                              # тестовый клиент без сети
    s3.get_object.return_value = {'Body': BytesIO(csv_bytes)}                                # ответ хранилища

    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'test-key')                                      # тестовый идентификатор
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'test-secret')                               # тестовый ключ
    monkeypatch.setenv('S3_BUCKET', 'test-bucket')                                           # тестовый бакет
    monkeypatch.setenv('S3_KEY', 'listings.csv')                                             # тестовый файл
    monkeypatch.setattr(train.boto3, 'client', Mock(return_value=s3))                        # подмена подключения

    result = train.read_s3_csv()                                                             # чтение CSV через функцию проекта

    s3.get_object.assert_called_once_with(Bucket='test-bucket', Key='listings.csv')          # параметры запроса
    pd.testing.assert_frame_equal(result, sample_data)                                       # сохранение данных при чтении


def test_split_data(sample_data, split_sample):
    train_data, validation_data, test_data = split_sample                                    # три выборки
    result = pd.concat([train_data, validation_data, test_data])                             # данные после подготовки

    assert len(sample_data) == 10                                                            # исходное количество строк
    assert len(result) == 7                                                                  # строки после удаления повтора и двух некорректных цен
    assert train_data['listing_id'].tolist() == [1, 2, 3]                                    # объявления train
    assert validation_data['listing_id'].tolist() == [4, 5]                                  # объявления validation
    assert test_data['listing_id'].tolist() == [6, 7]                                        # объявления test
    assert train_data['snapshot_date'].eq(pd.Timestamp('2026-03-21')).all()                  # дата train
    assert validation_data['snapshot_date'].eq(pd.Timestamp('2026-06-19')).all()             # дата validation
    assert test_data['snapshot_date'].eq(pd.Timestamp('2026-09-17')).all()                   # дата test
    assert result['price'].gt(0).all()                                                       # только положительные цены
    assert result['price'].notna().all()                                                     # отсутствие пропусков цены
    assert not result.duplicated(['listing_id', 'snapshot_date']).any()                      # уникальность объявления на дату
