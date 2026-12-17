import pickle

import numpy as np

import train


def _fit_pipeline(listings_sample):
    train_df, _, test_df = train.split_by_snapshot(listings_sample)
    pipeline = train.build_pipeline()
    pipeline.fit(train_df[train.FEATURE_COLUMNS], train_df["price"])
    return pipeline, test_df[train.FEATURE_COLUMNS].copy()


def test_pipeline_transforms_and_counts_predictions(listings_sample):
    pipeline, sample = _fit_pipeline(listings_sample)
    sample.loc[sample.index[0], "bathrooms"] = None
    sample.loc[sample.index[0], "neighbourhood_cleansed"] = "Unknown area"

    predictions = pipeline.predict(sample)
    prepared = pipeline.named_steps["prepare"].transform(sample)

    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()
    assert prepared.shape[0] == len(sample)
    assert prepared.shape[1] > len(train.NUMERIC_FEATURES)


def test_saved_pipeline_predictions_match(listings_sample, tmp_path):
    pipeline, sample = _fit_pipeline(listings_sample)
    path = tmp_path / "model.pkl"

    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    with path.open("rb") as file:
        restored = pickle.load(file)

    assert path.is_file()
    np.testing.assert_allclose(
        restored.predict(sample),
        pipeline.predict(sample),
        rtol=0,
        atol=1e-12,
    )
