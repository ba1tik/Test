"""Генерация демонстрационного набора данных о клиентах интернет-магазина."""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
N = 1200
ANALYSIS_DATE = pd.Timestamp("2026-12-08")

REGIONS = [
    "Москва", "Санкт-Петербург", "Московская область", "Краснодарский край",
    "Свердловская область", "Новосибирская область", "Республика Татарстан",
    "Нижегородская область", "Самарская область", "Ростовская область",
    "Красноярский край", "Челябинская область",
]
REGION_WEIGHTS = np.array([0.22, 0.13, 0.11, 0.09, 0.08, 0.07, 0.07, 0.06, 0.05, 0.05, 0.04, 0.03])
# Региональный коэффициент уровня среднего чека
REGION_CHECK_K = {
    "Москва": 1.35, "Санкт-Петербург": 1.20, "Московская область": 1.10,
    "Краснодарский край": 1.00, "Свердловская область": 0.95,
    "Новосибирская область": 0.95, "Республика Татарстан": 0.92,
    "Нижегородская область": 0.88, "Самарская область": 0.87,
    "Ростовская область": 0.90, "Красноярский край": 0.93, "Челябинская область": 0.85,
}


def generate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    client_id = np.arange(1, n + 1)
    gender = rng.choice(["Ж", "М"], size=n, p=[0.54, 0.46])
    # Возраст: нормальное распределение, ограниченное диапазоном 18–75 лет
    # (отбор с отклонением, чтобы избежать искусственного пика на границах)
    age = np.empty(n, dtype=int)
    filled = 0
    while filled < n:
        sample = rng.normal(38, 11.5, n - filled).round()
        sample = sample[(sample >= 18) & (sample <= 75)]
        age[filled:filled + sample.size] = sample.astype(int)
        filled += sample.size
    region = rng.choice(REGIONS, size=n, p=REGION_WEIGHTS)

    # Дата регистрации: плотность растёт к концу периода (развитие магазина)
    days = rng.triangular(0, 1250, 1430, n).round().astype(int)
    reg_date = pd.Timestamp("2023-01-01") + pd.to_timedelta(days, unit="D")

    # Число заказов: отрицательное биномиальное распределение (переоценка дисперсии)
    orders = rng.negative_binomial(n=2.2, p=0.24, size=n) + 1

    # Средний чек: нормальное распределение, зависит от региона и возраста
    k = np.array([REGION_CHECK_K[r] for r in region]) * (1 + 0.004 * (age - 38))
    avg_check = (rng.lognormal(mean=8.25, sigma=0.42, size=n) * k).round()

    # Дата последнего заказа: от даты регистрации до даты анализа
    max_gap = (ANALYSIS_DATE - reg_date).days
    gap = (rng.beta(1.6, 2.6, n) * max_gap).round().astype(int)
    last_order_date = reg_date + pd.to_timedelta(gap, unit="D")

    return pd.DataFrame({
        "client_id": client_id,
        "gender": gender,
        "age": age,
        "region": region,
        "reg_date": reg_date.date,
        "orders": orders,
        "avg_check": avg_check,
        "last_order_date": last_order_date.date,
    })


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "clients.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Сохранено {len(df)} записей -> {out}")
