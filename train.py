import os
import pickle
from pathlib import Path
import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAIN_DATE = "2026-03-21"
VAL_DATE = "2026-06-19"
TEST_DATE = "2026-09-17"

missing = [
    name for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
    if not os.environ.get(name)
]
if missing:
    raise RuntimeError("Задайте переменные окружения: " + ", ".join(missing))

s3 = boto3.client(
    "s3",
    endpoint_url="https://storage.yandexcloud.net",
    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
    region_name="ru-central1",
)
response = s3.get_object(Bucket="mlops26-course-bucket", Key="prepared/listings.csv")
df = pd.read_csv(response["Body"])

feature_columns = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms",
    "beds", "minimum_nights", "neighbourhood_cleansed", "property_type", "room_type",
]
train_df = df[df["snapshot_date"] == TRAIN_DATE]
val_df = df[df["snapshot_date"] == VAL_DATE]
test_df = df[df["snapshot_date"] == TEST_DATE]
if train_df.empty or val_df.empty or test_df.empty:
    raise RuntimeError("В listings.csv нет одной из дат снимка: март, июнь или сентябрь 2026")

X_train = train_df[feature_columns]
y_train = train_df["price"]
X_test = test_df[feature_columns]
y_test = test_df["price"]

print(f"train: {len(train_df)} ({TRAIN_DATE})")
print(f"validation: {len(val_df)} ({VAL_DATE})")
print(f"test: {len(test_df)} ({TEST_DATE})")

numeric_features = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
categorical_features = ["neighbourhood_cleansed", "property_type", "room_type"]

preprocessor = ColumnTransformer(
    transformers=[
        ("numbers", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric_features),
        ("categories", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ]
)

pipeline = Pipeline([
    ("prepare", preprocessor),
    ("model", Ridge(alpha=1.0)),
])
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

print("Метрики на тесте, сентябрь 2026:")
print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")
print(f"R2: {r2_score(y_test, predictions):.3f}")

output_dir = Path("/app/artifacts")
output_dir.mkdir(parents=True, exist_ok=True)
model_path = output_dir / "model.pkl"
with model_path.open("wb") as file:
    pickle.dump(pipeline, file)

print("Сохранено:", model_path)


