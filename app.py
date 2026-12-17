import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("/app/artifacts/model.pkl")
model = None


def load_model():
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model
    if model is None:
        model = load_model()
    yield


app = FastAPI(lifespan=lifespan)

class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@app.post("/predict")
def predict(listing: Listing):
    frame = pd.DataFrame([listing.model_dump()])
    price = float(model.predict(frame)[0])
    return {"predicted_price": round(price, 2)}