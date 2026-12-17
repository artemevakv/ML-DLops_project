import pandas as pd
from fastapi.testclient import TestClient

import app as api
import train


def test_predict_returns_price(listings_sample, monkeypatch):
    train_df, _, _ = train.split_by_snapshot(listings_sample)
    pipeline = train.build_pipeline()
    pipeline.fit(train_df[train.FEATURE_COLUMNS], train_df["price"])
    monkeypatch.setattr(api, "model", pipeline)

    row = train_df.iloc[0]
    payload = {
        "latitude": float(row["latitude"]),
        "longitude": float(row["longitude"]),
        "accommodates": int(row["accommodates"]),
        "bathrooms": float(row["bathrooms"]),
        "bedrooms": float(row["bedrooms"]),
        "beds": float(row["beds"]),
        "minimum_nights": float(row["minimum_nights"]),
        "neighbourhood_cleansed": str(row["neighbourhood_cleansed"]),
        "property_type": str(row["property_type"]),
        "room_type": str(row["room_type"]),
    }
    expected = round(float(pipeline.predict(pd.DataFrame([payload]))[0]), 2)

    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"predicted_price": expected}
