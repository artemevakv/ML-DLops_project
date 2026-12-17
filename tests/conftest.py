import pandas as pd
import pytest


@pytest.fixture
def listings_sample():
    return pd.DataFrame(
        {
            "listing_id": [1, 2, 3, 4, 5, 6],
            "snapshot_date": [
                "2026-03-21",
                "2026-03-21",
                "2026-03-21",
                "2026-06-19",
                "2026-09-17",
                "2026-09-17",
            ],
            "latitude": [51.50, 51.52, 51.48, 51.51, 51.49, 51.53],
            "longitude": [-0.12, -0.10, -0.15, -0.11, -0.13, -0.09],
            "accommodates": [2, 4, 1, 3, 2, 5],
            "bathrooms": [1.0, None, 1.0, 2.0, 1.0, 1.5],
            "bedrooms": [1.0, 2.0, 1.0, 2.0, 1.0, 3.0],
            "beds": [1.0, 2.0, 1.0, 2.0, 1.0, 3.0],
            "minimum_nights": [1.0, 2.0, 3.0, 1.0, 2.0, 1.0],
            "neighbourhood_cleansed": [
                "Westminster",
                "Hackney",
                "Westminster",
                "Camden",
                "Hackney",
                "Islington",
            ],
            "property_type": [
                "Entire rental unit",
                "Private room in rental unit",
                "Entire rental unit",
                "Entire rental unit",
                "Private room in rental unit",
                "Entire rental unit",
            ],
            "room_type": [
                "Entire home/apt",
                "Private room",
                "Entire home/apt",
                "Entire home/apt",
                "Private room",
                "Entire home/apt",
            ],
            "price": [120.0, 210.0, 90.0, 160.0, 130.0, 240.0],
        }
    )
