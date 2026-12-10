import pandas as pd
from pathlib import Path


path = Path("synerise_dataset")

def read_clean_parquet(
    file_path: str | Path, *, columns=None, deduplicate=True, filters=None
) -> pd.DataFrame:
    df = pd.read_parquet(file_path, columns=columns, filters=filters)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    if deduplicate:
        df = df.drop_duplicates(ignore_index=True)
    if "timestamp" in df.columns:
        df["day"] = df["timestamp"].dt.normalize()
    return df


def make_base_features(daily_counts: pd.DataFrame) -> pd.DataFrame:
    daily_counts = daily_counts.sort_index()
    days = pd.Series(daily_counts.index.get_level_values("day"), index=daily_counts.index)
    previous_buy_day = days.where(daily_counts["buy"].gt(0)).groupby(level="client_id", sort=False).ffill()
    previous_buy_day = previous_buy_day.groupby(level="client_id", sort=False).shift()
    eligible = (days - previous_buy_day).le(pd.Timedelta(days=60)).to_numpy()

    daily = daily_counts.reset_index(level="client_id")
    for action in daily_counts.columns:
        daily[f"{action}_active_days"] = daily[action].gt(0).astype("uint8")
    by_client = daily.groupby("client_id", sort=False)
    result_df = pd.DataFrame(index=daily_counts.index[eligible])
    for win in (1, 7, 14, 30, 60):
        totals = by_client.rolling(f"{win}D", closed="left", min_periods=0).sum().iloc[eligible]
        for action in daily_counts.columns:
            result_df[f"{action}_count_{win}d"] = totals[action].astype("uint32")
            result_df[f"{action}_active_days_{win}d"] = totals[f"{action}_active_days"].astype("uint8")
    
    return result_df


def make_activity_features(last_timestamps: pd.DataFrame, base_features: pd.DataFrame, feature_names: list[str]) -> None:
    previous_timestamps = last_timestamps.groupby(level='client_id').ffill().groupby(level='client_id').shift(1)
    previous_timestamps = previous_timestamps.reindex(base_features.index)
    days = pd.Series(data=base_features.index.get_level_values('day'), index=base_features.index)
    for name in feature_names:
        elapsed = (days - previous_timestamps[name]).dt.total_seconds() / 86400
        base_features[f'{name}_recency_days'] = elapsed[elapsed <= 60]
        base_features[f"{name}_ratio_7d_30d"] = (
            base_features[f"{name}_count_7d"] / base_features[f"{name}_count_30d"].where(base_features[f"{name}_count_30d"].ne(0))
        )
        previous_7d = base_features[f"{name}_count_14d"] - base_features[f"{name}_count_7d"]
        base_features[f"{name}_trend_7d"] = (
            base_features[f"{name}_count_7d"] / previous_7d.where(previous_7d.ne(0))
        )


def make_buy_intervals_features(base_features: pd.DataFrame, buys_clean: pd.DataFrame) -> None:
    buy_moments = buys_clean.drop_duplicates().sort_values(by=['client_id', 'timestamp'])
    elapsed = buy_moments.groupby("client_id")["timestamp"].diff()
    buy_moments['interval_days'] = elapsed.dt.total_seconds() / 86400
    base_features['buy_interval_mean'] = elapsed
    stats = (
        buy_moments.set_index('timestamp')
        .groupby('client_id')['interval_days']
        .expanding()
        .agg(["mean", "median", "std", "max"])
    )
    stats.columns = [f"buy_interval_{name}" for name in stats.columns]
    interval_features = pd.merge_asof(
        base_features.index.to_frame(index=False).sort_values('day'),
        stats.reset_index().sort_values('timestamp'),
        by='client_id',
        left_on='day',
        right_on='timestamp',
        direction='backward',
        allow_exact_matches=False,
    ).set_index(["client_id", "day"])[stats.columns]

    base_features[stats.columns] = interval_features
    base_features["buy_recency_to_interval"] = base_features['buy_recency_days'] / base_features['buy_interval_mean']


def make_timing_features(base_features: pd.DataFrame, time_stats: pd.DataFrame, daily_counts: pd.DataFrame) -> None:
    totals_timing = time_stats.sort_index().groupby(level="client_id").cumsum()
    totals_timing = totals_timing.groupby(level="client_id").shift(1, fill_value=0)
    totals_daily = daily_counts.sort_index().groupby(level="client_id").cumsum()
    totals_daily = totals_daily.groupby(level="client_id").shift(1, fill_value=0)

    for action, count_name in totals_timing.columns:
        period = count_name.removesuffix('_count')
        base_features[f'{action}_{period}_ratio'] = totals_timing[(action, count_name)] / totals_daily[action]


def make_conversion_features(base_features: pd.DataFrame, events_by_action: dict[str, pd.DataFrame], target_action: str) -> None:
    cart = events_by_action["cart"].sort_values("timestamp")
    target_at = f"{target_action}_at"
    target = events_by_action[target_action].rename(columns={"timestamp": target_at}).sort_values(target_at)
    cart_target = pd.merge_asof(
        left=cart,
        right=target,
        by=["client_id", "sku"],
        left_on='timestamp',
        right_on=target_at,
        direction='forward',
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=7),
    )
    cart_target["delay_hours"] = (cart_target[target_at] - cart_target["timestamp"]).dt.total_seconds() / 3600
    cart_target['hour_flag'] = cart_target['delay_hours'] <= 1
    cart_target['day_flag'] = cart_target['delay_hours'] <= 24
    cart_target['week_flag'] = cart_target['delay_hours'] <= 168
    cart_target['hour'] = cart_target['timestamp'].dt.floor('h')

    day_7day = cart_target.groupby(['client_id', 'day']).agg(
        day_sum=('day_flag', 'sum'),
        week_sum=('week_flag', 'sum'),
        total_adds=("timestamp", "size"),
    )
    cumul_day_7day = day_7day.sort_index().groupby(level='client_id').cumsum()
    hour_stats = cart_target.groupby(['client_id', 'hour']).agg(
        hour_sum=('hour_flag', 'sum'),
        total_adds_1h=("timestamp", "size"),
    )
    cumul_hour_stats = hour_stats.sort_index().groupby(level='client_id').cumsum()

    days = base_features.index.to_frame(index=False)
    days['cutoff_1d'] = days['day'] - pd.Timedelta(days=1)
    days['cutoff_7d'] = days['day'] - pd.Timedelta(days=7)
    days['cutoff_1h'] = days['day'] - pd.Timedelta(hours=1)

    result_day = pd.merge_asof(
        left=days.sort_values('cutoff_1d'),
        right=cumul_day_7day.reset_index().rename(columns={"day": "counts_day"}).sort_values("counts_day"),
        by='client_id',
        left_on="cutoff_1d",
        right_on="counts_day",
        direction='backward',
        allow_exact_matches=False,
    ).set_index(["client_id", "day"])
    result_7days = pd.merge_asof(
        left=days.sort_values('cutoff_7d'),
        right=cumul_day_7day.reset_index().rename(columns={"day": "counts_day"}).sort_values("counts_day"),
        by='client_id',
        left_on="cutoff_7d",
        right_on="counts_day",
        direction='backward',
        allow_exact_matches=False,
    ).set_index(["client_id", "day"])
    result_1hour = pd.merge_asof(
        left=days.sort_values('cutoff_1h'),
        right=cumul_hour_stats.reset_index().sort_values("hour"),
        by='client_id',
        left_on="cutoff_1h",
        right_on="hour",
        direction='backward',
        allow_exact_matches=False,
    ).set_index(["client_id", "day"])
    base_features[f'cart_to_{target_action}_rate_1h'] = result_1hour["hour_sum"] / result_1hour["total_adds_1h"]
    base_features[f'cart_to_{target_action}_rate_1d'] = result_day["day_sum"] / result_day["total_adds"]
    base_features[f'cart_to_{target_action}_rate_7d'] = result_7days["week_sum"] / result_7days["total_adds"]


def make_target(base_features, buys) -> None:
    buys = buys.sort_values('timestamp')
    client_and_day = base_features.index.to_frame(index=False).sort_values('day')
    next_buy = pd.merge_asof(
        left=client_and_day,
        right=buys,
        by='client_id',
        left_on='day',
        right_on='timestamp',
        direction='forward',
        allow_exact_matches=True,
    ).set_index(["client_id", "day"])
    window_end = pd.Series(next_buy.index.get_level_values("day"), index=next_buy.index) + pd.Timedelta(days=14)
    churn14d = (~next_buy["timestamp"].lt(window_end)).astype("UInt8")
    observed_until = buys["timestamp"].max().normalize()
    base_features["churn_14d"] = churn14d.where(window_end <= observed_until)



def make_features() -> None:
    source_files = {
        "buy": "product_buy.parquet",
        "cart": "add_to_cart.parquet",
        "remove": "remove_from_cart.parquet",
        "visit": "page_visit.parquet",
        "search": "search_query.parquet",
    }
    buyer_ids = pd.read_parquet(path / source_files["buy"], columns=["client_id"])["client_id"].dropna().unique()
    buyer_filter = [("client_id", "in", buyer_ids)]
    counts_by_action = {}
    events_by_action = {}
    for action, filename in source_files.items():
        is_search = action == "search"
        events = read_clean_parquet(
            path / filename,
            columns=["client_id", "timestamp"] if is_search else None,
            deduplicate=not is_search,
            filters=buyer_filter if action != "buy" else None,
        )

        hour = events['timestamp'].dt.hour
        week_day = events['timestamp'].dt.day_of_week

        events['is_night'] = (hour >= 22) | (hour < 6)
        events['is_morning'] = (hour >= 6) & (hour < 14)
        events['is_day'] = (hour >= 14) & (hour < 22)
        events['is_weekend'] = (week_day >= 5) & (week_day <= 6)


        counts_by_action[action] = events.groupby(["client_id", "day"], sort=False).agg(
            event_count=("timestamp", "size"),
            last_timestamp=("timestamp", "max"),
            night_count=('is_night', 'sum'),
            morning_count=('is_morning', 'sum'),
            day_count=('is_day', 'sum'),
            weekend_count=('is_weekend', 'sum')
        )
        if action in {"buy", "cart", "remove"}:
            columns = ["client_id", "sku", "timestamp"]
            if action == "cart":
                columns.append("day")
            events_by_action[action] = events[columns]
        
        del events
    daily_stats = pd.concat(counts_by_action, axis=1)
    daily_counts = daily_stats.xs("event_count", axis=1, level=1).fillna(0).astype("uint32")
    last_timestamps = daily_stats.xs("last_timestamp", axis=1, level=1).sort_index()

    names = ["night_count", "morning_count", "day_count", "weekend_count"]

    time_stats = daily_stats.loc[:, daily_stats.columns.get_level_values(1).isin(names)].sort_index().fillna(0)
    del counts_by_action, daily_stats
    base_features = make_base_features(daily_counts)
    make_activity_features(last_timestamps, base_features, daily_counts.columns.tolist())
    make_buy_intervals_features(base_features, events_by_action['buy'][["client_id", "timestamp"]])
    make_timing_features(base_features, time_stats, daily_counts)
    make_conversion_features(base_features, events_by_action, "buy")
    make_conversion_features(base_features, events_by_action, "remove")
    make_target(base_features, events_by_action["buy"][["client_id", "timestamp"]])
    base_features = base_features.dropna(subset=["churn_14d"])
    base_features.to_parquet(path=path / 'dataset.parquet')
if __name__ == '__main__':
    make_features()
