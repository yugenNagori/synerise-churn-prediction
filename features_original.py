from json import dumps
from pathlib import Path

import polars as pl


path = Path("synerise_dataset")
KEYS = ["client_id", "day"]
PERIODS = ("night", "morning", "day", "weekend")


def read_clean_parquet(
    file_path: str | Path, *, columns=None, deduplicate=True, buyers: pl.LazyFrame | None = None
) -> pl.LazyFrame:
    df = pl.scan_parquet(file_path)
    if columns is not None:
        df = df.select(columns)
    if buyers is not None:
        df = df.join(buyers, on="client_id", how="semi")
    timestamp_type = df.collect_schema().get("timestamp")
    if timestamp_type == pl.String:
        df = df.with_columns(pl.col("timestamp").str.to_datetime())
    elif timestamp_type == pl.Date:
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    elif timestamp_type is not None and timestamp_type.is_integer():
        df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    if deduplicate:
        df = df.unique()
    if timestamp_type is not None:
        df = df.with_columns(pl.col("timestamp").dt.truncate("1d").alias("day"))
    return df


def make_base_features(daily_counts: pl.DataFrame) -> pl.DataFrame:
    actions = daily_counts.drop(KEYS).columns
    daily = daily_counts.sort(KEYS).with_columns(
        (pl.col(action) > 0).cast(pl.UInt8).alias(f"{action}_active_days")
        for action in actions
    )
    result = daily.select(KEYS)
    for win in (1, 7, 14, 30, 60):
        totals = daily.rolling("day", period=f"{win}d", closed="left", group_by="client_id").agg(
            expr
            for action in actions
            for expr in (
                pl.col(action).sum().cast(pl.UInt32).alias(f"{action}_count_{win}d"),
                pl.col(f"{action}_active_days").sum().cast(pl.UInt8).alias(f"{action}_active_days_{win}d"),
            )
        )
        result = result.hstack(totals.drop(KEYS))
    return result


def make_activity_features(
    last_timestamps: pl.DataFrame, base_features: pl.DataFrame, feature_names: list[str]
) -> pl.DataFrame:
    features = []
    for name in feature_names:
        previous_timestamp = pl.col(name).forward_fill().shift(1).over("client_id")
        elapsed = (pl.col("day") - previous_timestamp).dt.total_nanoseconds() / 86_400_000_000_000
        recent = pl.col(f"{name}_count_7d")
        monthly = pl.col(f"{name}_count_30d")
        previous_7d = pl.col(f"{name}_count_14d") - recent
        features.extend((
            pl.when(elapsed <= 60).then(elapsed).alias(f"{name}_recency_days"),
            (recent / pl.when(monthly != 0).then(monthly)).alias(f"{name}_ratio_7d_30d"),
            (recent / pl.when(previous_7d != 0).then(previous_7d)).alias(f"{name}_trend_7d"),
        ))  
    return (
        base_features.hstack(last_timestamps.drop(KEYS))
        .with_columns(features)
        .drop(feature_names)
    )


def make_buy_intervals_features(base_features: pl.DataFrame, buys_clean: pl.DataFrame) -> pl.DataFrame:
    buy_moments = buys_clean.unique().sort("client_id", "timestamp").with_columns(
        (pl.col("timestamp").diff().over("client_id").dt.total_nanoseconds() / 86_400_000_000_000)
        .alias("interval_days")
    )
    window = buy_moments.group_by("client_id").len().get_column("len").max() or 1
    days = pl.col("interval_days")
    stats = buy_moments.select(
        "client_id", "timestamp",
        days.rolling_mean(window, min_samples=1).over("client_id").alias("buy_interval_mean"),
        days.rolling_median(window, min_samples=1).over("client_id").alias("buy_interval_median"),
        days.rolling_std(window, min_samples=1).over("client_id").alias("buy_interval_std"),
        days.rolling_max(window, min_samples=1).over("client_id").alias("buy_interval_max"),
    )
    aligned = (
        base_features.select(KEYS).sort("day")
        .join_asof(
            stats.sort("timestamp"), by="client_id", left_on="day", right_on="timestamp",
            allow_exact_matches=False, check_sortedness=False,
        )
        .sort(KEYS)
        .select("buy_interval_mean", "buy_interval_median", "buy_interval_std", "buy_interval_max")
    )
    return base_features.hstack(aligned).with_columns(
        (pl.col("buy_recency_days") / pl.col("buy_interval_mean")).alias("buy_recency_to_interval")
    )


def make_timing_features(
    base_features: pl.DataFrame, time_stats: pl.DataFrame, daily_counts: pl.DataFrame
) -> pl.DataFrame:
    def previous_total(name: str) -> pl.Expr:
        return pl.col(name).cast(pl.UInt64).cum_sum().shift(1, fill_value=0).over("client_id")

    timing = time_stats.hstack(daily_counts.drop(KEYS)).select(
        (previous_total(f"{action}_{period}_count") / previous_total(action)).alias(f"{action}_{period}_ratio")
        for action in daily_counts.drop(KEYS).columns
        for period in PERIODS
    )
    return base_features.hstack(timing)


def make_conversion_features(
    base_features: pl.DataFrame, events_by_action: dict[str, pl.DataFrame], target_action: str
) -> pl.DataFrame:
    cart = events_by_action["cart"].sort("timestamp")
    target_at = f"{target_action}_at"
    target = events_by_action[target_action].rename({"timestamp": target_at}).sort(target_at)
    delay_hours = (pl.col(target_at) - pl.col("timestamp")).dt.total_nanoseconds() / 3_600_000_000_000
    cart_target = cart.join_asof(
        target, by=["client_id", "sku"], left_on="timestamp", right_on=target_at,
        strategy="forward", allow_exact_matches=False, tolerance="7d", check_sortedness=False,
    ).with_columns(
        (delay_hours <= 1).fill_null(False).alias("hour_flag"),
        (delay_hours <= 24).fill_null(False).alias("day_flag"),
        (delay_hours <= 168).fill_null(False).alias("week_flag"),
        pl.col("timestamp").dt.truncate("1h").alias("hour"),
    )

    cumul_day_7day = cart_target.group_by(KEYS).agg(
        pl.col("day_flag").sum().alias("day_sum"),
        pl.col("week_flag").sum().alias("week_sum"),
        pl.len().alias("total_adds"),
    ).sort(KEYS).with_columns(
        pl.col("day_sum", "week_sum", "total_adds").cum_sum().over("client_id")
    )
    cumul_hour_stats = cart_target.group_by("client_id", "hour").agg(
        pl.col("hour_flag").sum().alias("hour_sum"),
        pl.len().alias("total_adds_1h"),
    ).sort("client_id", "hour").with_columns(
        pl.col("hour_sum", "total_adds_1h").cum_sum().over("client_id")
    )

    for span, count, total, time_key, history in (
        ("1h", "hour_sum", "total_adds_1h", "hour", cumul_hour_stats),
        ("1d", "day_sum", "total_adds", "day", cumul_day_7day),
        ("7d", "week_sum", "total_adds", "day", cumul_day_7day),
    ):
        cutoff = pl.col("day").dt.offset_by(f"-{span}").alias("cutoff")
        rates = (
            base_features.select(*KEYS, cutoff).sort("cutoff")
            .join_asof(
                history.sort(time_key), by="client_id", left_on="cutoff", right_on=time_key,
                allow_exact_matches=False, check_sortedness=False,
            )
            .sort(KEYS)
            .select((pl.col(count) / pl.col(total)).alias(f"cart_to_{target_action}_rate_{span}"))
        )
        base_features = base_features.hstack(rates)
    return base_features


def make_target(base_features: pl.DataFrame, buys: pl.DataFrame) -> pl.DataFrame:
    observed_until = buys.select(pl.col("timestamp").max().dt.truncate("1d")).item()
    window_end = pl.col("day").dt.offset_by("14d")
    target = (
        base_features.select(KEYS).sort("day")
        .join_asof(
            buys.sort("timestamp"), by="client_id", left_on="day", right_on="timestamp",
            strategy="forward", check_sortedness=False,
        )
        .sort(KEYS)
        .select(
            pl.when(window_end <= observed_until)
            .then(~(pl.col("timestamp") < window_end).fill_null(False))
            .cast(pl.UInt8)
            .alias("churn_14d")
        )
    )
    return base_features.hstack(target)


def write_features(features: pl.DataFrame, output: Path) -> None:
    features = features.select(pl.exclude(KEYS), *KEYS)
    schema = features.to_arrow().schema
    day_dtype = f"datetime64[{features.schema['day'].time_unit}]"
    metadata = {
        "index_columns": KEYS,
        "columns": [
            {"name": name, "field_name": name, "pandas_type": pandas_type, "numpy_type": numpy_type, "metadata": None}
            for name, pandas_type, numpy_type in (
                ("churn_14d", "uint8", "UInt8"),
                ("client_id", str(schema.field("client_id").type), str(schema.field("client_id").type)),
                ("day", "datetime", day_dtype),
            )
        ],
    }
    features.write_parquet(output, compression="snappy", arrow_schema=schema.with_metadata({"pandas": dumps(metadata)}))


def make_features() -> None:
    source_files = {
        "buy": "product_buy.parquet",
        "cart": "add_to_cart.parquet",
        "remove": "remove_from_cart.parquet",
        "visit": "page_visit.parquet",
        "search": "search_query.parquet",
    }
    buyers = (
        pl.scan_parquet(path / source_files["buy"])
        .select("client_id")
        .unique()
        .collect(engine="streaming")
        .lazy()
    )
    counts_by_action = {}
    events_by_action = {}
    for action, filename in source_files.items():
        is_search = action == "search"
        events = read_clean_parquet(
            path / filename,
            columns=["client_id", "timestamp"] if is_search else None,
            deduplicate=not is_search,
            buyers=buyers if action != "buy" else None,
        )

        hour = pl.col("timestamp").dt.hour()
        week_day = pl.col("timestamp").dt.weekday()
        counts = events.with_columns(
            ((hour >= 22) | (hour < 6)).alias("is_night"),
            ((hour >= 6) & (hour < 14)).alias("is_morning"),
            ((hour >= 14) & (hour < 22)).alias("is_day"),
            (week_day >= 6).alias("is_weekend"),
        ).drop_nulls(KEYS).group_by(KEYS).agg(
            pl.len().alias(f"{action}_event_count"),
            pl.col("timestamp").max().alias(f"{action}_last_timestamp"),
            *(pl.col(f"is_{period}").sum().alias(f"{action}_{period}_count") for period in PERIODS),
        )
        if action in {"buy", "cart", "remove"}:
            columns = ["client_id", "sku", "timestamp"]
            if action == "cart":
                columns.append("day")
            counts_by_action[action], events_by_action[action] = pl.collect_all(
                [counts, events.select(columns)], engine="streaming",
            )
        else:
            counts_by_action[action] = counts.collect(engine="streaming")

    daily_stats = counts_by_action.pop("buy")
    for action in ("cart", "remove", "visit", "search"):
        daily_stats = daily_stats.join(counts_by_action.pop(action), on=KEYS, how="full", coalesce=True)
    daily_stats = daily_stats.sort(KEYS)
    actions = list(source_files)
    daily_counts = daily_stats.select(
        *KEYS, *(pl.col(f"{action}_event_count").fill_null(0).alias(action) for action in actions)
    )
    last_timestamps = daily_stats.select(
        *KEYS, *(pl.col(f"{action}_last_timestamp").alias(action) for action in actions)
    )
    time_stats = daily_stats.select(
        *KEYS, *(pl.col(f"{action}_{period}_count").fill_null(0) for action in actions for period in PERIODS)
    )
    del daily_stats
    base_features = make_base_features(daily_counts)
    base_features = make_activity_features(last_timestamps, base_features, actions)
    buys = events_by_action["buy"].select("client_id", "timestamp")
    base_features = make_buy_intervals_features(base_features, buys)
    base_features = make_timing_features(base_features, time_stats, daily_counts)
    base_features = make_conversion_features(base_features, events_by_action, "buy")
    base_features = make_conversion_features(base_features, events_by_action, "remove")
    base_features = base_features.filter(pl.col("buy_count_60d") > 0)
    base_features = make_target(base_features, buys).drop_nulls("churn_14d")
    write_features(base_features, path / "dataset.parquet")


if __name__ == "__main__":
    make_features()
