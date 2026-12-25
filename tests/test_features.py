from __future__ import annotations

import numpy as np
import pytest

from src.config import TARGET
from src.data.prepare import clean
from src.features import build_preprocessor


@pytest.fixture(scope="module")
def features(raw_df, cols):
    return clean(raw_df)[cols]


@pytest.fixture(scope="module")
def preprocessor(params, features):
    return build_preprocessor(params).fit(features)


def test_unknown_category_does_not_crash(preprocessor, features):
    unseen = features.head(1).copy()
    unseen.loc[:, "contract_type"] = "lifetime"
    assert preprocessor.transform(unseen).shape[0] == 1


def test_column_order_does_not_matter(preprocessor, features, cols):
    shuffled = features.head(10)[list(reversed(cols))]
    np.testing.assert_allclose(preprocessor.transform(features.head(10)), preprocessor.transform(shuffled))


def test_numeric_features_are_scaled(params, preprocessor, features):
    numeric = preprocessor.transform(features)[:, : len(params["features"]["numeric"])]
    np.testing.assert_allclose(numeric.mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(numeric.std(axis=0), 1, atol=1e-9)


def test_missing_numeric_is_imputed(preprocessor, features):
    row = features.head(1).copy()
    row.loc[:, "total_charges"] = np.nan
    assert np.isfinite(preprocessor.transform(row)).all()


def test_single_row_has_full_width(preprocessor, features):
    assert preprocessor.transform(features.head(1)).shape == (
        1,
        preprocessor.transform(features).shape[1],
    )


def test_target_and_id_are_not_features(cols):
    assert TARGET not in cols
    assert "customer_id" not in cols
    assert len(cols) == len(set(cols))
