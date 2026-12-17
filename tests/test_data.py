import io

import pandas as pd
import pytest

import train


def test_split_prepares_three_snapshots(listings_sample):
    train_df, val_df, test_df = train.split_by_snapshot(listings_sample)

    assert list(train_df["snapshot_date"].unique()) == [train.TRAIN_DATE]
    assert list(val_df["snapshot_date"].unique()) == [train.VAL_DATE]
    assert list(test_df["snapshot_date"].unique()) == [train.TEST_DATE]
    assert len(train_df) == 3
    assert len(val_df) == 1
    assert len(test_df) == 2
    assert "listing_id" not in train.FEATURE_COLUMNS
    assert "snapshot_date" not in train.FEATURE_COLUMNS
    assert "price" not in train.FEATURE_COLUMNS


def test_split_requires_every_snapshot(listings_sample):
    incomplete = listings_sample[listings_sample["snapshot_date"] != train.TEST_DATE]

    with pytest.raises(RuntimeError, match="сентябр"):
        train.split_by_snapshot(incomplete)


def test_read_listings_uses_course_object(monkeypatch, listings_sample):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "local-test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "local-test")
    payload = listings_sample.to_csv(index=False).encode()
    calls = {}

    class FakeS3:
        def get_object(self, *, Bucket, Key):
            calls["Bucket"] = Bucket
            calls["Key"] = Key
            return {"Body": io.BytesIO(payload)}

    def fake_client(service, **kwargs):
        calls["service"] = service
        calls["endpoint"] = kwargs.get("endpoint_url")
        return FakeS3()

    monkeypatch.setattr(train.boto3, "client", fake_client)
    loaded = train.read_listings()

    assert calls["service"] == "s3"
    assert calls["endpoint"] == "https://storage.yandexcloud.net"
    assert calls["Bucket"] == train.BUCKET
    assert calls["Key"] == train.KEY
    pd.testing.assert_frame_equal(
        loaded.reset_index(drop=True),
        listings_sample.reset_index(drop=True),
        check_dtype=False,
    )


def test_read_listings_requires_keys(monkeypatch):
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)

    with pytest.raises(RuntimeError, match="AWS_ACCESS_KEY_ID"):
        train.read_listings()
