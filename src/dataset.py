"""Candidate table assembly and user-grouped train/validation splitting."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def build_candidate_and_target_table(
    user_product_table: pd.DataFrame,
    user_table: pd.DataFrame,
    product_table: pd.DataFrame,
    orders_df: pd.DataFrame,
    train_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join user and product features onto (user_id, product_id) candidates and attach target.

    Args:
        user_product_table: Aggregated user-product candidate features DataFrame.
        user_table: Aggregated user features DataFrame.
        product_table: Aggregated product features DataFrame.
        orders_df: Full orders DataFrame containing ``order_id``, ``user_id``, and ``eval_set``.
        train_df: Train order items DataFrame containing ``order_id``, ``product_id``,
            and ``reordered``.

    Returns:
        Candidate modeling DataFrame with user, product, and user-product features plus
        binary integer target ``bought_next_order`` (``0`` or ``1``).
    """
    up_copy = user_product_table.copy()
    u_copy = user_table.copy()
    p_copy = product_table.copy()
    orders_copy = orders_df.copy()
    train_copy = train_df.copy()

    modeling_table = up_copy.merge(
        u_copy, on="user_id", how="left", validate="many_to_one"
    ).merge(
        p_copy, on="product_id", how="left", validate="many_to_one"
    )

    train_orders = orders_copy.loc[
        (orders_copy["eval_set"] == "train")
        & (orders_copy["user_id"].isin(u_copy["user_id"])),
        [
            "order_id",
            "user_id",
            "order_dow",
            "order_hour_of_day",
            "days_since_prior_order",
        ],
    ]

    train_context = train_orders[
        ["user_id", "order_dow", "order_hour_of_day", "days_since_prior_order"]
    ].rename(
        columns={
            "order_dow": "target_order_dow",
            "order_hour_of_day": "target_order_hour_of_day",
            "days_since_prior_order": "target_days_since_prior_order",
        }
    )
    modeling_table = modeling_table.merge(
        train_context, on="user_id", how="left", validate="many_to_one"
    )
    modeling_table["days_since_last_buy_total"] = (
        modeling_table["up_days_since_last_buy"]
        + modeling_table["target_days_since_prior_order"]
    )
    cycle_denom = modeling_table["prod_avg_days_between_reorders"].replace(0.0, np.nan)
    modeling_table["days_ratio_to_prod_cycle"] = (
        modeling_table["days_since_last_buy_total"] / cycle_denom
    )

    train_purchases = (
        train_orders.merge(
            train_copy[["order_id", "product_id", "reordered"]],
            on="order_id",
            how="inner",
        )[["user_id", "product_id"]]
        .drop_duplicates()
        .assign(bought_next_order=1)
    )

    modeling_table = modeling_table.merge(
        train_purchases,
        on=["user_id", "product_id"],
        how="left",
        validate="one_to_one",
    )
    modeling_table["bought_next_order"] = (
        modeling_table["bought_next_order"].fillna(0).astype(int)
    )

    return modeling_table


def split_by_user_id(
    modeling_table: pd.DataFrame,
    val_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split candidate rows into train and validation sets grouped by user_id.

    Args:
        modeling_table: Candidate modeling DataFrame containing ``user_id``.
        val_size: Fraction of unique users to allocate to validation (e.g., ``0.2``).
        random_state: Seed for reproducible user partitioning.

    Returns:
        Tuple ``(train_df_model, val_df_model)`` with disjoint ``user_id`` sets.
    """
    model_copy = modeling_table.copy()
    unique_users = np.sort(model_copy["user_id"].unique())

    train_users, val_users = train_test_split(
        unique_users,
        test_size=val_size,
        random_state=random_state,
        shuffle=True,
    )

    train_df_model = model_copy.loc[model_copy["user_id"].isin(train_users)].copy()
    val_df_model = model_copy.loc[model_copy["user_id"].isin(val_users)].copy()

    return train_df_model, val_df_model


def validate_modeling_splits(
    modeling_table: pd.DataFrame,
    train_df_model: pd.DataFrame,
    val_df_model: pd.DataFrame,
) -> None:
    """Validate split integrity, zero user overlap, row conservation, and binary targets.

    Args:
        modeling_table: Full candidate modeling DataFrame prior to splitting.
        train_df_model: Training split DataFrame.
        val_df_model: Validation split DataFrame.

    Raises:
        AssertionError: If user disjointness, row count conservation, or binary target
            constraints are violated.
    """
    model_df = modeling_table.copy()
    train_df = train_df_model.copy()
    val_df = val_df_model.copy()

    assert set(train_df["user_id"]).isdisjoint(set(val_df["user_id"])), (
        "Data leakage detected: overlapping user_ids between train and validation splits."
    )
    assert len(train_df) + len(val_df) == len(model_df), (
        f"Row conservation failed: train ({len(train_df)}) + val ({len(val_df)}) "
        f"!= modeling_table ({len(model_df)})."
    )

    for name, df in (
        ("modeling_table", model_df),
        ("train_df_model", train_df),
        ("val_df_model", val_df),
    ):
        assert "bought_next_order" in df.columns, (
            f"Missing bought_next_order column in {name}."
        )
        assert not df["bought_next_order"].isna().any(), (
            f"NaN values found in {name}.bought_next_order."
        )
        assert pd.api.types.is_integer_dtype(df["bought_next_order"]), (
            f"{name}.bought_next_order must have integer dtype, got {df['bought_next_order'].dtype}."
        )
        assert set(df["bought_next_order"].unique()).issubset({0, 1}), (
            f"{name}.bought_next_order contains values outside {{0, 1}}."
        )


if __name__ == "__main__":
    try:
        from src.features import (
            build_product_table,
            build_user_product_table,
            build_user_table,
            validate_feature_tables,
        )
        from src.prep import (
            add_basket_and_cart_helpers,
            add_order_recency_helpers,
            create_mock_data,
            sample_train_users_and_prior,
            validate_orders_items,
        )
    except ModuleNotFoundError:
        from features import (
            build_product_table,
            build_user_product_table,
            build_user_table,
            validate_feature_tables,
        )
        from prep import (
            add_basket_and_cart_helpers,
            add_order_recency_helpers,
            create_mock_data,
            sample_train_users_and_prior,
            validate_orders_items,
        )

    mock_orders, mock_prior = create_mock_data()
    mock_train = pd.DataFrame(
        {
            "order_id": [4, 4, 4, 7],
            "product_id": [101, 103, 999, 201],
            "add_to_cart_order": [1, 2, 3, 1],
            "reordered": [1, 1, 0, 1],
        }
    )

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

    up_table = build_user_product_table(
        items_prior_enriched_df, orders_prior_enriched_df
    )
    u_table = build_user_table(
        items_prior_enriched_df, orders_prior_enriched_df
    )
    p_table = build_product_table(items_prior_enriched_df)
    validate_feature_tables(up_table, u_table, p_table)

    modeling_df = build_candidate_and_target_table(
        up_table, u_table, p_table, mock_orders, mock_train
    )
    train_split_df, val_split_df = split_by_user_id(
        modeling_df, val_size=0.2, random_state=42
    )
    validate_modeling_splits(modeling_df, train_split_df, val_split_df)

    print(
        f"modeling_table: shape={modeling_df.shape}, "
        f"train={train_split_df.shape}, val={val_split_df.shape}"
    )
    print("\nbought_next_order value counts:")
    print(modeling_df["bought_next_order"].value_counts().sort_index())
