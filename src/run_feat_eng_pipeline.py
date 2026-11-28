"""End-to-end feature engineering and dataset split runner for Instacart reorder modeling."""

import gc
from pathlib import Path

import pandas as pd

from src.dataset import (
    build_candidate_and_target_table,
    split_by_user_id,
    validate_modeling_splits,
)
from src.features import (
    build_product_table,
    build_user_product_table,
    build_user_table,
    validate_feature_tables,
)
from src.prep import (
    add_basket_and_cart_helpers,
    add_order_recency_helpers,
    sample_train_users_and_prior,
    validate_orders_items,
)

SAMPLE_SIZE = 2000
RANDOM_STATE = 42
VAL_SIZE = 0.2
SAVE_PARQUET = True
OUTPUT_DIR = Path("data/processed")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = (
    PROJECT_ROOT / "data" / "raw"
    if (PROJECT_ROOT / "data" / "raw" / "orders.csv").exists()
    else PROJECT_ROOT / "data"
)

ORDERS_DTYPES = {
    "order_id": "int32",
    "user_id": "int32",
    "eval_set": "category",
    "order_number": "int16",
    "order_dow": "int8",
    "order_hour_of_day": "int8",
    "days_since_prior_order": "float32",
}

ORDER_PRODUCTS_DTYPES = {
    "order_id": "int32",
    "product_id": "int32",
    "add_to_cart_order": "int16",
    "reordered": "int8",
}

def run_pipeline() -> None:
    """Load raw CSVs, execute prep, feature, and dataset stages, and print diagnostics."""
    print(f"Loading raw data from {DATA_DIR} ...")
    orders_df = pd.read_csv(DATA_DIR / "orders.csv", dtype=ORDERS_DTYPES)
    prior_df = pd.read_csv(
        DATA_DIR / "order_products__prior.csv", dtype=ORDER_PRODUCTS_DTYPES
    )
    train_df = pd.read_csv(
        DATA_DIR / "order_products__train.csv", dtype=ORDER_PRODUCTS_DTYPES
    )
    raw_shapes = {
        "orders_df": orders_df.shape,
        "prior_df": prior_df.shape,
        "train_df": train_df.shape,
    }

    # Data preparation & recency/cart helpers
    orders_prior, items_prior = sample_train_users_and_prior(
        orders_df=orders_df,
        prior_df=prior_df,
        sample_size=SAMPLE_SIZE,
        random_state=RANDOM_STATE,
    )
    del prior_df
    gc.collect()

    orders_prior_enriched = add_order_recency_helpers(orders_prior)
    items_prior_enriched = add_basket_and_cart_helpers(
        items_prior, orders_prior_enriched
    )
    validate_orders_items(
        orders_prior_enriched, items_prior_enriched, items_prior
    )

    # Feature table aggregation
    user_product_table = build_user_product_table(
        items_prior_enriched, orders_prior_enriched
    )
    user_table = build_user_table(items_prior_enriched, orders_prior_enriched)
    product_table = build_product_table(items_prior_enriched)
    validate_feature_tables(user_product_table, user_table, product_table)

    # Candidate & target assembly and user-grouped split
    modeling_table = build_candidate_and_target_table(
        user_product_table=user_product_table,
        user_table=user_table,
        product_table=product_table,
        orders_df=orders_df,
        train_df=train_df,
    )
    train_df_model, val_df_model = split_by_user_id(
        modeling_table=modeling_table,
        val_size=VAL_SIZE,
        random_state=RANDOM_STATE,
    )
    validate_modeling_splits(modeling_table, train_df_model, val_df_model)

    if SAVE_PARQUET:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        parquet_tables = {
            "user_product_table.parquet": user_product_table,
            "user_table.parquet": user_table,
            "product_table.parquet": product_table,
            "modeling_table.parquet": modeling_table,
            "train_df_model.parquet": train_df_model,
            "val_df_model.parquet": val_df_model,
        }
        for filename, df in parquet_tables.items():
            df.to_parquet(OUTPUT_DIR / filename, index=False)
        print(f"Saved {len(parquet_tables)} Parquet files to {OUTPUT_DIR}/")

    # Summary diagnostics
    print("=== Pipeline Summary Diagnostics ===")
    print("[Raw Input Shapes]")
    for name, shape in raw_shapes.items():
        print(f"{name}: {shape}")

    print("[Prepared & feature table shapes]")
    main_tables = [
        ("orders_prior_enriched", orders_prior_enriched),
        ("items_prior_enriched", items_prior_enriched),
        ("user_product_table", user_product_table),
        ("user_table", user_table),
        ("product_table", product_table),
        ("modeling_table", modeling_table),
        ("train_df_model", train_df_model),
        ("val_df_model", val_df_model),
    ]
    for name, df in main_tables:
        print(f"{name}: {df.shape}")

    train_users_count = train_df_model["user_id"].nunique()
    val_users_count = val_df_model["user_id"].nunique()
    print("[Unique user_id Counts]")
    print(f"train_df_model: {train_users_count}")
    print(f"val_df_model: {val_users_count}")
    print(f"total: {train_users_count + val_users_count}")

    overall_pos_rate = modeling_table["bought_next_order"].mean()
    train_pos_rate = train_df_model["bought_next_order"].mean()
    val_pos_rate = val_df_model["bought_next_order"].mean()
    print("[bought_next_order positive rates]")
    print(
        f"modeling_table: {overall_pos_rate:.4f}"
        f"({modeling_table['bought_next_order'].sum()}/{len(modeling_table)})"
    )
    print(
        f"train_df_model: {train_pos_rate:.4f}"
        f"({train_df_model['bought_next_order'].sum()}/{len(train_df_model)})"
    )
    print(
        f"val_df_model: {val_pos_rate:.4f}"
        f"({val_df_model['bought_next_order'].sum()}/{len(val_df_model)})"
    )

# modeling_table: 0.0971(12867/132466)
# train_df_model: 0.0972(10306/106077)
# val_df_model: 0.0970(2561/26389)

if __name__ == "__main__":
    run_pipeline()
