"""Модуль статистического анализа клиентской базы интернет-магазина"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANALYSIS_DATE = pd.Timestamp("2026-12-08")

REQUIRED_COLUMNS = [
    "client_id", "gender", "age", "region",
    "reg_date", "orders", "avg_check", "last_order_date",
]
NUMERIC_COLUMNS = ["age", "orders", "avg_check"]

AGE_BINS = [0, 24, 34, 44, 54, 64, 200]
AGE_LABELS = ["18–24", "25–34", "35–44", "45–54", "55–64", "65 и старше"]

# Географические координаты центров регионов (широта, долгота)
REGION_COORDS = {
    "Москва": (55.75, 37.62),
    "Санкт-Петербург": (59.94, 30.31),
    "Московская область": (55.50, 37.50),
    "Краснодарский край": (45.04, 38.98),
    "Свердловская область": (56.84, 60.60),
    "Новосибирская область": (55.01, 82.93),
    "Республика Татарстан": (55.79, 49.12),
    "Нижегородская область": (56.33, 44.00),
    "Самарская область": (53.20, 50.15),
    "Ростовская область": (47.22, 39.70),
    "Красноярский край": (56.01, 92.87),
    "Челябинская область": (55.16, 61.40),
}

SEGMENT_ORDER = ["VIP-клиенты", "Лояльные", "Новые / перспективные", "Обычные", "Спящие (риск оттока)"]


# ---------------------------------------------------------------- подготовка
def validate_data(df: pd.DataFrame) -> list[str]:
    """Проверка структуры и корректности исходных данных."""
    problems: list[str] = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        problems.append("Отсутствуют обязательные столбцы: " + ", ".join(missing))
        return problems
    if df.empty:
        problems.append("Файл не содержит ни одной записи")
    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            problems.append(f"Столбец «{col}» должен содержать числовые значения")
        elif df[col].isna().any():
            problems.append(f"Столбец «{col}» содержит пропущенные значения")
    if df["client_id"].duplicated().any():
        problems.append("Идентификаторы client_id должны быть уникальными")
    if pd.api.types.is_numeric_dtype(df["age"]) and ((df["age"] < 18) | (df["age"] > 100)).any():
        problems.append("Возраст клиента должен лежать в диапазоне 18–100 лет")
    if pd.api.types.is_numeric_dtype(df["orders"]) and (df["orders"] < 0).any():
        problems.append("Количество заказов не может быть отрицательным")
    if pd.api.types.is_numeric_dtype(df["avg_check"]) and (df["avg_check"] <= 0).any():
        problems.append("Средний чек должен быть положительным")
    return problems


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Приведение типов и расчёт производных признаков."""
    d = df.copy()
    for col in ("reg_date", "last_order_date"):
        d[col] = pd.to_datetime(d[col], errors="coerce")
    d["age_group"] = pd.cut(d["age"], bins=AGE_BINS, labels=AGE_LABELS)
    d["revenue"] = d["orders"] * d["avg_check"]
    d["tenure_months"] = ((ANALYSIS_DATE - d["reg_date"]).dt.days / 30.44).round(1)
    d["recency_days"] = (ANALYSIS_DATE - d["last_order_date"]).dt.days
    d["reg_year"] = d["reg_date"].dt.year
    return d


# ------------------------------------------------- частоты и доли категорий
def frequencies(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Таблица частот и долей значений категориального признака."""
    res = df[column].value_counts(dropna=False).rename_axis("category").reset_index(name="count")
    res["share_pct"] = (res["count"] / len(df) * 100).round(2)
    res["cum_share_pct"] = res["share_pct"].cumsum().round(2)
    res.columns = ["Значение", "Частота", "Доля, %", "Накопленная доля, %"]
    return res


def cross_frequencies(df: pd.DataFrame, row: str, col: str) -> pd.DataFrame:
    """Таблица сопряжённости двух категориальных признаков (в процентах)."""
    return (pd.crosstab(df[row], df[col], normalize="index") * 100).round(1)


# ---------------------------------------------------- описательные статистики
def descriptive_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Основные описательные статистики количественных признаков."""
    rows = []
    for col in columns:
        s = df[col].dropna()
        if s.empty:
            continue
        mode = s.mode()
        std = s.std(ddof=1)
        mean = s.mean()
        rows.append({
            "Признак": col,
            "n": int(s.size),
            "Среднее": round(mean, 2),
            "Медиана": round(s.median(), 2),
            "Мода": round(float(mode.iloc[0]), 2) if len(mode) else np.nan,
            "Мин.": round(float(s.min()), 2),
            "Q1": round(float(s.quantile(0.25)), 2),
            "Q3": round(float(s.quantile(0.75)), 2),
            "Макс.": round(float(s.max()), 2),
            "СКО": round(float(std), 2),
            "CV, %": round(float(std / mean * 100), 1) if mean else np.nan,
            "Асимметрия": round(float(s.skew()), 2),
            "Эксцесс": round(float(s.kurt()), 2),
        })
    return pd.DataFrame(rows)


def group_stats(df: pd.DataFrame, group: str, value: str) -> pd.DataFrame:
    """Описательные статистики признака в разрезе групп."""
    g = df.groupby(group, observed=True)[value]
    res = pd.DataFrame({
        "n": g.size(),
        "Среднее": g.mean().round(2),
        "Медиана": g.median().round(2),
        "СКО": g.std(ddof=1).round(2),
        "Мин.": g.min(),
        "Макс.": g.max(),
    }).rename_axis("Группа").reset_index()
    res["Доля группы, %"] = (res["n"] / len(df) * 100).round(2)
    return res


# --------------------------------------------------------------- сегментация
def value_matrix(df: pd.DataFrame, q: int = 3) -> pd.DataFrame:
    """Матрица «частота заказов × уровень среднего чека»."""
    d = df.copy()
    d["orders_level"] = pd.qcut(
        d["orders"].rank(method="first"), q=q, labels=["Редкие", "Средние", "Частые"]
    )
    d["check_level"] = pd.qcut(
        d["avg_check"].rank(method="first"), q=q, labels=["Низкий", "Средний", "Высокий"]
    )
    return pd.crosstab(d["orders_level"], d["check_level"]).rename_axis(
        index="Частота заказов", columns="Уровень среднего чека"
    )


def rfm_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    """RFM-сегментация: баллы R (давность), F (частота), M (выручка)."""
    d = df.copy()
    d["R"] = pd.qcut(d["recency_days"].rank(method="first"), q=3, labels=[3, 2, 1]).astype(int)
    d["F"] = pd.qcut(d["orders"].rank(method="first"), q=3, labels=[1, 2, 3]).astype(int)
    d["M"] = pd.qcut(d["revenue"].rank(method="first"), q=3, labels=[1, 2, 3]).astype(int)
    d["RFM"] = d["R"] * 100 + d["F"] * 10 + d["M"]

    conditions = [
        (d["R"] == 3) & (d["F"] == 3) & (d["M"] == 3),
        (d["R"] >= 2) & (d["F"] >= 2) & (d["M"] >= 2),
        (d["R"] == 3) & (d["F"] <= 2),
        (d["R"] == 1) & (d["F"] >= 2),
    ]
    choices = ["VIP-клиенты", "Лояльные", "Новые / перспективные", "Спящие (риск оттока)"]
    d["segment"] = np.select(conditions, choices, default="Обычные")
    return d


def segment_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Профиль RFM-сегментов: численность, доля, средние показатели."""
    g = df.groupby("segment", observed=True)
    res = pd.DataFrame({
        "Клиентов": g.size(),
        "Средний чек, ₽": g["avg_check"].mean().round(0),
        "Заказов в среднем": g["orders"].mean().round(1),
        "Выручка, ₽": g["revenue"].sum().round(0),
        "Давность, дн.": g["recency_days"].mean().round(0),
    }).rename(columns={"segment": "Сегмент"}).reset_index()
    res["Доля, %"] = (res["Клиентов"] / len(df) * 100).round(2)
    res["Доля выручки, %"] = (res["Выручка, ₽"] / res["Выручка, ₽"].sum() * 100).round(2)
    order = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    return (res.rename(columns={"segment": "Сегмент"})
              .sort_values("Сегмент", key=lambda s: s.map(order)).reset_index(drop=True))


# ------------------------------------------------------------ география
def region_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Сводка по регионам с географическими координатами."""
    g = df.groupby("region", observed=True).agg(
        clients=("client_id", "size"),
        avg_check=("avg_check", "mean"),
        orders=("orders", "sum"),
        revenue=("revenue", "sum"),
    ).reset_index()
    g["share_pct"] = (g["clients"] / len(df) * 100).round(2)
    g["avg_check"] = g["avg_check"].round(0)
    g["revenue"] = g["revenue"].round(0)
    g["lat"] = g["region"].map(lambda r: REGION_COORDS.get(r, (np.nan, np.nan))[0])
    g["lon"] = g["region"].map(lambda r: REGION_COORDS.get(r, (np.nan, np.nan))[1])
    return g.sort_values("clients", ascending=False).reset_index(drop=True)
