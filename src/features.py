"""Feature aggregation functions for Instacart reorder prediction."""

import numpy as np
import pandas as pd


def build_user_product_table(
    items_prior_enriched: pd.DataFrame,
    orders_prior_enriched: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate interaction, recency, cart, and reorder-rate features per (user_id, product_id).

    Args:
        items_prior_enriched: Enriched prior items DataFrame from
            ``add_basket_and_cart_helpers``.
        orders_prior_enriched: Enriched prior orders DataFrame from
            ``add_order_recency_helpers``.

    Returns:
        DataFrame with unique ``["user_id", "product_id"]`` columns and aggregated
        user-product features.
    """
    items_df = items_prior_enriched.copy()
    orders_df = orders_prior_enriched.copy()

    user_total_orders = (
        orders_df.groupby("user_id")["order_id"]
        .nunique()
        .rename("user_total_orders")
        .reset_index()
    )

    user_product_table = items_df.groupby(
        ["user_id", "product_id"], as_index=False
    ).agg(
        up_order_count=("order_id", "count"),
        up_nb_reordered=("reordered", "sum"),
        up_first_order_number=("order_number", "min"),
        up_orders_since_last_buy=("order_number_reverse", "min"),
        up_days_since_last_buy=("days_before_last_order", "min"),
        up_order_strike=("up_order_strike", "sum"),
        up_cart_pos_mean=("add_to_cart_order", "mean"),
        up_rel_cart_pos_mean=("relative_cart_pos", "mean"),
        up_rev_cart_pos_mean=("reverse_cart_position", "mean"),
    )

    user_product_table = user_product_table.merge(
        user_total_orders,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    user_product_table["up_order_share"] = np.where(
        user_product_table["user_total_orders"] > 0,
        user_product_table["up_order_count"]
        / user_product_table["user_total_orders"].where(
            user_product_table["user_total_orders"] > 0, 1
        ),
        0.0,
    )

    orders_after_first = (
        user_product_table["user_total_orders"]
        - user_product_table["up_first_order_number"]
    )
    user_product_table["up_post_first_reorder_rate"] = np.where(
        orders_after_first > 0,
        (user_product_table["up_order_count"] - 1)
        / orders_after_first.where(orders_after_first > 0, 1),
        0.0,
    )

    return user_product_table


def build_user_table(
    items_prior_enriched: pd.DataFrame,
    orders_prior_enriched: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate basket size, order-gap cadence, and reorder propensity per user_id.

    Args:
        items_prior_enriched: Enriched prior items DataFrame from
            ``add_basket_and_cart_helpers``.
        orders_prior_enriched: Enriched prior orders DataFrame from
            ``add_order_recency_helpers``.

    Returns:
        DataFrame with one row per unique ``user_id`` and aggregated user features.
    """
    items_df = items_prior_enriched.copy()
    orders_df = orders_prior_enriched.copy()

    user_ids = (
        orders_df[["user_id"]]
        .drop_duplicates()
        .sort_values("user_id")
        .reset_index(drop=True)
    )

    user_baskets = (
        items_df[["order_id", "user_id", "basket_size"]]
        .drop_duplicates()
        .groupby("user_id", as_index=False)
        .agg(
            user_basket_mean=("basket_size", "mean"),
            user_basket_std=("basket_size", "std"),
        )
    )

    user_cadence = (
        orders_df.loc[orders_df["order_number"] > 1]
        .groupby("user_id", as_index=False)
        .agg(
            user_days_since_mean=("days_since_prior_order", "mean"),
            user_days_since_std=("days_since_prior_order", "std"),
        )
    )

    user_reorder = items_df.groupby("user_id", as_index=False).agg(
        user_reorder_rate=("reordered", "mean")
    )

    user_table = (
        user_ids.merge(user_baskets, on="user_id", how="left", validate="one_to_one")
        .merge(user_cadence, on="user_id", how="left", validate="one_to_one")
        .merge(user_reorder, on="user_id", how="left", validate="one_to_one")
    )

    return user_table


def build_product_table(items_prior_enriched: pd.DataFrame) -> pd.DataFrame:
    """Aggregate popularity, reorder rate, cart position, and repeat intervals per product_id.

    Args:
        items_prior_enriched: Enriched prior items DataFrame from
            ``add_basket_and_cart_helpers``.

    Returns:
        DataFrame with one row per unique ``product_id`` and aggregated product features.
    """
    items_df = items_prior_enriched.copy()

    product_summary = items_df.groupby("product_id", as_index=False).agg(
        prod_total_orders=("order_id", "count"),
        prod_unique_users=("user_id", "nunique"),
        prod_reorder_rate=("reordered", "mean"),
        prod_rel_cart_pos_mean=("relative_cart_pos", "mean"),
    )

    reordered_days = (
        items_df.loc[(items_df["reordered"] == 1) & (items_df["order_number"] > 1)]
        .groupby("product_id", as_index=False)
        .agg(prod_avg_days_between_reorders=("days_since_prior_order", "mean"))
    )

    ordered_items = items_df.sort_values(
        ["user_id", "product_id", "order_number"]
    ).copy()
    ordered_items["order_gap"] = ordered_items.groupby(["user_id", "product_id"])[
        "order_number"
    ].diff()
    reordered_order_gaps = (
        ordered_items.loc[ordered_items["reordered"] == 1]
        .groupby("product_id", as_index=False)
        .agg(prod_avg_orders_between_reorders=("order_gap", "mean"))
    )

    product_table = product_summary.merge(
        reordered_days, on="product_id", how="left", validate="one_to_one"
    ).merge(
        reordered_order_gaps, on="product_id", how="left", validate="one_to_one"
    )

    return product_table


def validate_feature_tables(
    user_product_table: pd.DataFrame,
    user_table: pd.DataFrame,
    product_table: pd.DataFrame,
) -> None:
    """Validate key uniqueness, rate bounds, and absence of infinities across feature tables.

    Args:
        user_product_table: Aggregated user-product features DataFrame.
        user_table: Aggregated user features DataFrame.
        product_table: Aggregated product features DataFrame.

    Raises:
        AssertionError: If key uniqueness, rate range, or infinity checks fail.
    """
    up_df = user_product_table.copy()
    u_df = user_table.copy()
    p_df = product_table.copy()

    assert {"user_id", "product_id"}.issubset(up_df.columns), (
        "user_product_table must contain user_id and product_id as standard columns."
    )
    assert "user_id" in u_df.columns, (
        "user_table must contain user_id as a standard column."
    )
    assert "product_id" in p_df.columns, (
        "product_table must contain product_id as a standard column."
    )

    assert not up_df.duplicated(subset=["user_id", "product_id"]).any(), (
        "Duplicate (user_id, product_id) keys found in user_product_table."
    )
    assert not u_df.duplicated(subset=["user_id"]).any(), (
        "Duplicate user_id keys found in user_table."
    )
    assert not p_df.duplicated(subset=["product_id"]).any(), (
        "Duplicate product_id keys found in product_table."
    )

    rate_checks = [
        ("user_product_table", up_df, "up_order_share"),
        ("user_product_table", up_df, "up_post_first_reorder_rate"),
        ("user_table", u_df, "user_reorder_rate"),
        ("product_table", p_df, "prod_reorder_rate"),
    ]
    for table_name, df, col in rate_checks:
        non_null = df[col].dropna()
        assert ((non_null >= 0.0) & (non_null <= 1.0)).all(), (
            f"{table_name}.{col} has values outside [0.0, 1.0]."
        )

    for table_name, df in (
        ("user_product_table", up_df),
        ("user_table", u_df),
        ("product_table", p_df),
    ):
        numeric_cols = df.select_dtypes(include=[np.number])
        assert not np.isinf(numeric_cols.to_numpy()).any(), (
            f"Found inf/-inf values in {table_name}."
        )


if __name__ == "__main__":
    try:
        from src.prep import (
            add_basket_and_cart_helpers,
            add_order_recency_helpers,
            create_mock_data,
            sample_train_users_and_prior,
        )
    except ModuleNotFoundError:
        from prep import (
            add_basket_and_cart_helpers,
            add_order_recency_helpers,
            create_mock_data,
            sample_train_users_and_prior,
        )

    mock_orders, mock_prior = create_mock_data()
    orders_prior_df, items_prior_df = sample_train_users_and_prior(
        mock_orders, mock_prior, sample_size=2, random_state=42
    )
    orders_prior_enriched_df = add_order_recency_helpers(orders_prior_df)
    items_prior_enriched_df = add_basket_and_cart_helpers(
        items_prior_df, orders_prior_enriched_df
    )

    up_table = build_user_product_table(
        items_prior_enriched_df, orders_prior_enriched_df
    )
    u_table = build_user_table(
        items_prior_enriched_df, orders_prior_enriched_df
    )
    p_table = build_product_table(items_prior_enriched_df)

    validate_feature_tables(up_table, u_table, p_table)

    for name, table in (
        ("user_product_table", up_table),
        ("user_table", u_table),
        ("product_table", p_table),
    ):
        print(f"{name}: shape={table.shape}, columns={list(table.columns)}")


# user_product_table: shape=(6, 14), columns=['user_id', 'product_id', 'up_order_count', 'up_nb_reordered', 'up_first_order_number', 'up_orders_since_last_buy', 'up_days_since_last_buy', 'up_order_strike', 'up_cart_pos_mean', 'up_rel_cart_pos_mean', 'up_rev_cart_pos_mean', 'user_total_orders', 'up_order_share', 'up_post_first_reorder_rate']
# user_table: shape=(2, 6), columns=['user_id', 'user_basket_mean', 'user_basket_std', 'user_days_since_mean', 'user_days_since_std', 'user_reorder_rate']
# product_table: shape=(6, 7), columns=['product_id', 'prod_total_orders', 'prod_unique_users', 'prod_reorder_rate', 'prod_rel_cart_pos_mean', 'prod_avg_days_between_reorders', 'prod_avg_orders_between_reorders']