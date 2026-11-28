"""Data preparation and helper functions for Instacart reorder prediction."""

import numpy as np
import pandas as pd


def sample_train_users_and_prior(
    orders_df: pd.DataFrame,
    prior_df: pd.DataFrame,
    sample_size: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw a reproducible sample of train users and extract their prior orders and items.

    Args:
        orders_df: Orders DataFrame containing ``order_id``, ``user_id``, ``eval_set``,
            ``order_number``, ``order_dow``, ``order_hour_of_day``, and
            ``days_since_prior_order``.
        prior_df: Prior order items DataFrame containing ``order_id``, ``product_id``,
            ``add_to_cart_order``, and ``reordered``.
        sample_size: Number of unique ``user_id`` values with a ``"train"`` order to sample.
        random_state: Seed for reproducible user sampling.

    Returns:
        Tuple ``(orders_prior, items_prior)`` containing the sampled users' ``"prior"``
        orders and corresponding prior item purchases.
    """
    orders_copy = orders_df.copy()
    prior_copy = prior_df.copy()

    if sample_size < 0:
        raise ValueError(f"sample_size must be non-negative, got {sample_size}.")

    train_users = np.sort(
        orders_copy.loc[orders_copy["eval_set"] == "train", "user_id"].unique()
    )
    if sample_size > len(train_users):
        raise ValueError(
            f"sample_size ({sample_size}) exceeds available train users ({len(train_users)})."
        )

    sampled_users = (
        pd.Series(train_users)
        .sample(n=sample_size, replace=False, random_state=random_state)
        .to_numpy()
    )

    orders_prior = orders_copy.loc[
        orders_copy["user_id"].isin(sampled_users)
        & (orders_copy["eval_set"] == "prior")
    ].copy()
    items_prior = prior_copy.loc[
        prior_copy["order_id"].isin(orders_prior["order_id"])
    ].copy()

    return orders_prior, items_prior


def add_order_recency_helpers(orders_prior: pd.DataFrame) -> pd.DataFrame:
    """Add backward-looking order index and distance-to-last-prior-order metrics per user.

    Args:
        orders_prior: Prior orders DataFrame for sampled users.

    Returns:
        Copy of ``orders_prior`` sorted by ``["user_id", "order_number"]`` with
        ``order_number_reverse`` and ``days_before_last_order`` added, and
        ``days_since_prior_order`` filled with ``0.0`` where ``order_number == 1``.
    """
    orders_prior_enriched = (
        orders_prior.copy()
        .sort_values(["user_id", "order_number"])
        .reset_index(drop=True)
    )

    max_order_number = orders_prior_enriched.groupby("user_id")[
        "order_number"
    ].transform("max")
    orders_prior_enriched["order_number_reverse"] = (
        max_order_number - orders_prior_enriched["order_number"]
    )

    orders_prior_enriched["days_since_prior_order"] = orders_prior_enriched[
        "days_since_prior_order"
    ].astype(float)
    orders_prior_enriched.loc[
        orders_prior_enriched["order_number"] == 1, "days_since_prior_order"
    ] = 0.0

    next_order_days = orders_prior_enriched.groupby("user_id")[
        "days_since_prior_order"
    ].shift(-1, fill_value=0.0)
    orders_prior_enriched["days_before_last_order"] = (
        next_order_days.iloc[::-1]
        .groupby(orders_prior_enriched["user_id"].iloc[::-1], sort=False)
        .cumsum()
        .iloc[::-1]
        .astype(float)
    )

    return orders_prior_enriched


def add_basket_and_cart_helpers(
    items_prior: pd.DataFrame,
    orders_prior_enriched: pd.DataFrame,
) -> pd.DataFrame:
    """Attach order-level context and compute item-level cart position and recency weights.

    Args:
        items_prior: Prior order items DataFrame.
        orders_prior_enriched: Enriched prior orders DataFrame from
            ``add_order_recency_helpers``.

    Returns:
        Enriched prior items DataFrame with ``basket_size``, order recency context,
        ``relative_cart_pos``, ``reverse_cart_position``, and ``up_order_strike``.
    """
    items_copy = items_prior.copy()
    orders_copy = orders_prior_enriched.copy()

    items_copy["basket_size"] = items_copy.groupby("order_id")["order_id"].transform(
        "size"
    )

    order_context_cols = [
        "order_id",
        "user_id",
        "order_number",
        "order_number_reverse",
        "days_since_prior_order",
        "days_before_last_order",
    ]
    items_prior_enriched = items_copy.merge(
        orders_copy[order_context_cols],
        on="order_id",
        how="left",
        validate="many_to_one",
    )

    items_prior_enriched["relative_cart_pos"] = (
        items_prior_enriched["add_to_cart_order"]
        / items_prior_enriched["basket_size"]
    )
    items_prior_enriched["reverse_cart_position"] = (
        items_prior_enriched["basket_size"]
        - items_prior_enriched["add_to_cart_order"]
        + 1
    )
    items_prior_enriched["up_order_strike"] = 1.0 / (
        2.0 ** items_prior_enriched["order_number_reverse"]
    )

    return items_prior_enriched


def validate_orders_items(
    orders_prior_enriched: pd.DataFrame,
    items_prior_enriched: pd.DataFrame,
    items_prior: pd.DataFrame,
) -> None:
    """Validate row counts, boundary values, and absence of nulls or infinities.

    Args:
        orders_prior_enriched: Enriched prior orders DataFrame.
        items_prior_enriched: Enriched prior items DataFrame.
        items_prior: Original sampled prior items DataFrame before enrichment.

    Raises:
        AssertionError: If row counts, boundary constraints, or null/infinity checks fail.
    """
    orders_enriched = orders_prior_enriched.copy()
    items_enriched = items_prior_enriched.copy()
    items_raw = items_prior.copy()

    assert len(items_enriched) == len(items_raw), (
        f"Row count mismatch after join: expected {len(items_raw)}, got {len(items_enriched)}."
    )

    if not orders_enriched.empty:
        latest_idx = orders_enriched.groupby("user_id")["order_number"].idxmax()
        latest_rows = orders_enriched.loc[latest_idx]
        assert (latest_rows["order_number_reverse"] == 0).all(), (
            "Max order_number row per user must have order_number_reverse == 0."
        )
        assert (latest_rows["days_before_last_order"] == 0.0).all(), (
            "Latest prior order per user must have days_before_last_order == 0."
        )

    assert (
        (items_enriched["relative_cart_pos"] > 0)
        & (items_enriched["relative_cart_pos"] <= 1)
    ).all(), "relative_cart_pos must be strictly in (0, 1]."

    orders_numeric = orders_enriched.select_dtypes(include=[np.number])
    items_numeric = items_enriched.select_dtypes(include=[np.number])
    assert not np.isinf(orders_numeric.to_numpy()).any(), (
        "Found inf/-inf values in orders_prior_enriched."
    )
    assert not np.isinf(items_numeric.to_numpy()).any(), (
        "Found inf/-inf values in items_prior_enriched."
    )

    orders_required_cols = [
        "order_id",
        "user_id",
        "eval_set",
        "order_number",
        "days_since_prior_order",
        "order_number_reverse",
        "days_before_last_order",
    ]
    items_required_cols = [
        "order_id",
        "product_id",
        "add_to_cart_order",
        "reordered",
        "basket_size",
        "user_id",
        "order_number",
        "order_number_reverse",
        "days_since_prior_order",
        "days_before_last_order",
        "relative_cart_pos",
        "reverse_cart_position",
        "up_order_strike",
    ]
    assert not orders_enriched[orders_required_cols].isna().any().any(), (
        "Unexpected NaN values found in orders_prior_enriched key/derived columns."
    )
    assert not items_enriched[items_required_cols].isna().any().any(), (
        "Unexpected NaN values found in items_prior_enriched key/derived columns."
    )


def create_mock_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a tiny synthetic mock dataset for pipeline verification.

    Returns:
        Tuple ``(mock_orders, mock_prior)`` with 3 users, mixed ``eval_set``
        values, and multiple orders.
    """
    mock_orders = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "user_id": [1, 1, 1, 1, 2, 2, 2, 3, 3],
            "eval_set": [
                "prior",
                "prior",
                "prior",
                "train",
                "prior",
                "prior",
                "train",
                "prior",
                "test",
            ],
            "order_number": [1, 2, 3, 4, 1, 2, 3, 1, 2],
            "order_dow": [1, 2, 0, 1, 3, 4, 5, 0, 6],
            "order_hour_of_day": [9, 10, 11, 10, 14, 15, 16, 8, 12],
            "days_since_prior_order": [
                np.nan,
                7.0,
                14.0,
                5.0,
                np.nan,
                10.0,
                4.0,
                np.nan,
                6.0,
            ],
        }
    )

    mock_prior = pd.DataFrame(
        {
            "order_id": [1, 1, 2, 3, 3, 3, 5, 5, 6, 8],
            "product_id": [101, 102, 101, 101, 103, 104, 201, 202, 201, 301],
            "add_to_cart_order": [1, 2, 1, 1, 2, 3, 1, 2, 1, 1],
            "reordered": [0, 0, 1, 1, 0, 0, 0, 0, 1, 0],
        }
    )

    return mock_orders, mock_prior


if __name__ == "__main__":
    mock_orders, mock_prior = create_mock_data()

    orders_prior_df, items_prior_df = sample_train_users_and_prior(
        mock_orders, mock_prior, sample_size=2, random_state=42
    )
    orders_prior_enriched_df = add_order_recency_helpers(orders_prior_df)
    items_prior_enriched_df = add_basket_and_cart_helpers(
        items_prior_df, orders_prior_enriched_df
    )
    validate_orders_items(
        orders_prior_enriched_df, items_prior_enriched_df, items_prior_df
    )

    print("Verification passed!")
    print("orders_prior_enriched:\n", orders_prior_enriched_df)
    print("items_prior_enriched:\n", items_prior_enriched_df)
