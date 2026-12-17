"""Веб-приложение «Анализ структуры клиентской базы интернет-магазина».

Запуск: streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis as an

st.set_page_config(page_title="Анализ клиентской базы", layout="wide", page_icon="📊")

DATA_FILE = Path(__file__).parent / "data" / "clients.csv"
ACCENT = "#1f77b4"
PALETTE = px.colors.qualitative.Set2

# --------------------------------------------------------------- загрузка
@st.cache_data
def load_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Боковая панель: загрузка данных и фильтры."""
    st.sidebar.header("Исходные данные")
    uploaded = st.sidebar.file_uploader("Импорт CSV-файла клиентов", type=["csv"])
    if uploaded is not None:
        df = load_csv(uploaded)

    st.sidebar.header("Фильтры")
    regions = st.sidebar.multiselect("Регион", sorted(df["region"].unique()), default=[])
    genders = st.sidebar.multiselect("Пол", sorted(df["gender"].unique()), default=[])
    age_min, age_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.sidebar.slider("Возраст, лет", age_min, age_max, (age_min, age_max))
    d_min, d_max = df["reg_date"].min().date(), df["reg_date"].max().date()
    date_range = st.sidebar.date_input("Дата регистрации", (d_min, d_max), min_value=d_min, max_value=d_max)

    out = df
    if regions:
        out = out[out["region"].isin(regions)]
    if genders:
        out = out[out["gender"].isin(genders)]
    out = out[(out["age"] >= age_range[0]) & (out["age"] <= age_range[1])]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        out = out[(out["reg_date"].dt.date >= date_range[0]) & (out["reg_date"].dt.date <= date_range[1])]
    return out


def kpi_row(df: pd.DataFrame) -> None:
    c = st.columns(5)
    c[0].metric("Клиентов", f"{len(df):,}".replace(",", " "))
    c[1].metric("Средний чек, ₽", f"{df['avg_check'].mean():,.0f}".replace(",", " "))
    c[2].metric("Медианный чек, ₽", f"{df['avg_check'].median():,.0f}".replace(",", " "))
    c[3].metric("Заказов на клиента", f"{df['orders'].mean():.1f}")
    c[4].metric("Выручка, ₽", f"{df['revenue'].sum():,.0f}".replace(",", " "))


# ------------------------------------------------------------------ вкладки
def tab_data(df: pd.DataFrame) -> None:
    st.subheader("Импорт и подготовка данных")
    st.markdown(
        "Приложение принимает CSV-файл со столбцами: `client_id`, `gender`, `age`, "
        "`region`, `reg_date`, `orders`, `avg_check`, `last_order_date`. "
        "После загрузки выполняется проверка структуры и расчёт производных признаков "
        "(возрастная группа, выручка, срок жизни клиента, давность последнего заказа)."
    )
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("**Результаты валидации**")
        problems = an.validate_data(df)
        if problems:
            for p in problems:
                st.error(p)
        else:
            st.success("Структура данных корректна, ошибок не обнаружено")
    with c2:
        st.markdown("**Описание признаков**")
        st.dataframe(pd.DataFrame({
            "Признак": ["gender", "age", "region", "reg_date", "orders", "avg_check", "last_order_date"],
            "Тип": ["категориальный", "количественный", "категориальный", "дата", "количественный", "количественный", "дата"],
            "Назначение": ["пол клиента", "возраст, лет", "регион проживания", "дата регистрации",
                           "число заказов", "средний чек, ₽", "дата последнего заказа"],
        }), hide_index=True, width="stretch")

    st.markdown("**Фрагмент подготовленных данных**")
    st.dataframe(df.head(15), hide_index=True, width="stretch")
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("Скачать подготовленные данные (CSV)", csv, "clients_prepared.csv", "text/csv")


def tab_frequencies(df: pd.DataFrame) -> None:
    st.subheader("Частоты и доли категорий клиентов")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Распределение по полу**")
        f = an.frequencies(df, "gender")
        st.dataframe(f, hide_index=True, width="stretch")
        fig = px.pie(f, names="Значение", values="Частота", hole=0.45,
                     color_discrete_sequence=PALETTE)
        fig.update_traces(textinfo="label+percent")
        fig.update_layout(height=340, margin=dict(t=30, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Распределение по возрастным группам**")
        f2 = an.frequencies(df, "age_group")
        st.dataframe(f2, hide_index=True, width="stretch")
        fig = px.bar(f2, x="Значение", y="Частота", text="Доля, %", color_discrete_sequence=[ACCENT])
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(height=340, margin=dict(t=30, b=10, l=10, r=10),
                          xaxis_title="Возрастная группа", yaxis_title="Число клиентов")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Распределение по регионам**")
    f3 = an.frequencies(df, "region")
    st.dataframe(f3, hide_index=True, width="stretch")
    fig = px.bar(f3, x="Значение", y="Частота", text="Доля, %", color_discrete_sequence=[ACCENT])
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=420, margin=dict(t=30, b=10, l=10, r=10),
                      xaxis_title="Регион", yaxis_title="Число клиентов")
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Таблица сопряжённости: пол × возрастная группа, %**")
    st.dataframe(an.cross_frequencies(df, "gender", "age_group"), width="stretch")


def tab_descriptive(df: pd.DataFrame) -> None:
    st.subheader("Описательные статистики")
    cols = ["age", "orders", "avg_check", "revenue"]
    st.markdown("**Основные статистики количественных признаков**")
    st.dataframe(an.descriptive_stats(df, cols), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Гистограмма среднего чека**")
        fig = px.histogram(df, x="avg_check", nbins=40, marginal="box",
                           color_discrete_sequence=[ACCENT])
        fig.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10),
                          xaxis_title="Средний чек, ₽", yaxis_title="Число клиентов")
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.markdown("**Диаграмма размахов среднего чека по полу**")
        fig = px.box(df, x="gender", y="avg_check", color="gender",
                     color_discrete_sequence=PALETTE, points="outliers")
        fig.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10),
                          xaxis_title="Пол", yaxis_title="Средний чек, ₽", showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Средний чек и число заказов в разрезе возрастных групп**")
    st.dataframe(an.group_stats(df, "age_group", "avg_check"), hide_index=True, width="stretch")
    st.markdown("**Средний чек в разрезе регионов**")
    st.dataframe(an.group_stats(df, "region", "avg_check"), hide_index=True, width="stretch")


def tab_geo(df: pd.DataFrame) -> None:
    st.subheader("Географическая карта клиентской базы")
    geo = an.region_summary(df).dropna(subset=["lat", "lon"])
    if geo.empty:
        st.warning("Для выбранных регионов отсутствуют географические координаты")
        return
    fig = px.scatter_geo(
        geo, lat="lat", lon="lon", size="clients", color="avg_check",
        hover_name="region", size_max=42, projection="natural earth",
        color_continuous_scale="Blues",
        labels={"clients": "Клиентов", "avg_check": "Средний чек, ₽"},
    )
    # Внимание: scope="europe" использовать нельзя — он задаёт подложку Северной
    # Америки. Границы вычисляются по координатам маркеров (fitbounds="locations").
    fig.update_geos(fitbounds="locations", visible=False, showcountries=True,
                    countrycolor="#b0b0b0", showland=True, landcolor="#f2f2f2")
    fig.update_layout(height=560, margin=dict(t=30, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Сводная таблица по регионам**")
    st.dataframe(geo.rename(columns={
        "region": "Регион", "clients": "Клиентов", "avg_check": "Средний чек, ₽",
        "orders": "Заказов", "revenue": "Выручка, ₽", "share_pct": "Доля, %",
    }).drop(columns=["lat", "lon"]), hide_index=True, width="stretch")


def tab_segments(df: pd.DataFrame) -> None:
    st.subheader("Сегментация клиентской базы")
    seg = an.rfm_segmentation(df)

    st.markdown("**1. Матрица «частота заказов × уровень среднего чека»**")
    matrix = an.value_matrix(df)
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.dataframe(matrix, width="stretch")
    with c2:
        fig = px.imshow(matrix, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x="Уровень среднего чека", y="Частота заказов", color="Клиентов"))
        fig.update_layout(height=330, margin=dict(t=30, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**2. RFM-сегментация**")
    prof = an.segment_profile(seg)
    st.dataframe(prof, hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(prof, x="Сегмент", y="Клиентов", text="Доля, %",
                     color="Сегмент", color_discrete_sequence=PALETTE)
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10), showlegend=False,
                          xaxis_title="Сегмент", yaxis_title="Число клиентов")
        st.plotly_chart(fig, width="stretch")
    with c2:
        fig = px.bar(prof, x="Сегмент", y="Доля выручки, %", text="Доля выручки, %",
                     color="Сегмент", color_discrete_sequence=PALETTE)
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(height=380, margin=dict(t=30, b=10, l=10, r=10), showlegend=False,
                          xaxis_title="Сегмент", yaxis_title="Доля выручки, %")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**3. Правила сегментации**")
    st.dataframe(pd.DataFrame({
        "Сегмент": ["VIP-клиенты", "Лояльные", "Новые / перспективные", "Обычные", "Спящие (риск оттока)"],
        "Условие (баллы R, F, M)": ["R=3, F=3, M=3", "R≥2, F≥2, M≥2", "R=3, F≤2",
                                    "прочие сочетания", "R=1, F≥2"],
        "Рекомендация": ["персональные предложения, программа привилегий",
                         "удержание: бонусы за повторные покупки",
                         "онбординг, скидка на первый повторный заказ",
                         "массовые рассылки и акции",
                         "реактивация: купон с ограниченным сроком действия"],
    }), hide_index=True, width="stretch")

    st.markdown("**Клиенты выбранного сегмента**")
    chosen = st.selectbox("Сегмент", an.SEGMENT_ORDER)
    st.dataframe(seg[seg["segment"] == chosen][
        ["client_id", "gender", "age", "region", "orders", "avg_check", "revenue",
         "recency_days", "R", "F", "M", "segment"]
    ].sort_values("revenue", ascending=False).head(20), hide_index=True, width="stretch")


def tab_dynamics(df: pd.DataFrame) -> None:
    st.subheader("Динамика привлечения клиентов")
    by_year = df.groupby("reg_year").size().rename("Клиентов").reset_index()
    by_year.columns = ["Год регистрации", "Клиентов"]
    c1, c2 = st.columns(2)
    with c1:
        st.dataframe(by_year, hide_index=True, width="stretch")
    with c2:
        fig = px.bar(by_year, x="Год регистрации", y="Клиентов",
                     color_discrete_sequence=[ACCENT], text="Клиентов")
        fig.update_traces(textposition="outside")
        fig.update_layout(height=340, margin=dict(t=30, b=10, l=10, r=10))
        st.plotly_chart(fig, width="stretch")

    monthly = df.set_index("reg_date").resample("ME").size().rename("Клиентов").reset_index()
    monthly.columns = ["Месяц", "Клиентов"]
    fig = px.line(monthly, x="Месяц", y="Клиентов", markers=True, color_discrete_sequence=[ACCENT])
    fig.update_layout(height=360, margin=dict(t=30, b=10, l=10, r=10))
    st.plotly_chart(fig, width="stretch")


def main() -> None:
    st.title("Анализ структуры клиентской базы интернет-магазина")
    st.caption("Первичный статистический анализ: частоты и доли категорий, описательные статистики, география, сегментация")

    if not DATA_FILE.exists():
        st.error("Демонстрационный набор данных не найден. Выполните generate_data.py")
        return
    raw = load_csv(DATA_FILE)
    df = an.prepare_data(raw)
    filtered = sidebar_filters(df)

    st.sidebar.markdown("---")
    st.sidebar.metric("Отобрано клиентов", f"{len(filtered)} из {len(df)}")
    if filtered.empty:
        st.warning("По заданным фильтрам не найдено ни одного клиента")
        return

    kpi_row(filtered)
    st.markdown("---")
    tabs = st.tabs(["Данные", "Частоты и доли", "Описательные статистики",
                    "География", "Сегментация", "Динамика"])
    with tabs[0]:
        tab_data(filtered)
    with tabs[1]:
        tab_frequencies(filtered)
    with tabs[2]:
        tab_descriptive(filtered)
    with tabs[3]:
        tab_geo(filtered)
    with tabs[4]:
        tab_segments(filtered)
    with tabs[5]:
        tab_dynamics(filtered)


if __name__ == "__main__":
    main()
