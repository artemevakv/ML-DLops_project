import os
import pickle
from pathlib import Path
import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
response = s3.get_object(Bucket="mlops26-course-bucket", Key="prepared/train.csv")
df = pd.read_csv(response["Body"])

feature_columns = [
    "latitude", "longitude", "accommodates", "bathrooms", "bedrooms",
    "beds", "minimum_nights", "neighbourhood_cleansed", "property_type", "room_type",
]
X = df[feature_columns]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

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

print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
print(f"RMSE: {root_mean_squared_error(y_test, predictions):.2f}")
print(f"R2: {r2_score(y_test, predictions):.3f}")

output_dir = Path("/app/artifacts")
output_dir.mkdir(parents=True, exist_ok=True)
model_path = output_dir / "model.pkl"
with model_path.open("wb") as file:
    pickle.dump(pipeline, file)

print("Сохранено:", model_path)


