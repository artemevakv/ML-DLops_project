import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
EXAMPLES = {
    "Базовая": ROOT / "samples" / "june_predictions.csv",
    "Новая": ROOT / "samples" / "september_predictions.csv",
}
PRICE = "predicted_price"
MODEL_PATH = ROOT / "model.pkl"
ROOM_LABELS = {
    "Entire home/apt": "Вся квартира",
    "Private room": "Отдельная комната",
    "Shared room": "Место в комнате",
    "Hotel room": "Номер",
}
ROOM_ORDER = ["Вся квартира", "Отдельная комната", "Номер", "Место в комнате"]
COLORS = {"Базовая": "#8E9AA3", "Новая": "#C46B5A"}
BIN_EDGES = list(range(0, 501, 50))


@st.cache_resource
def load_saved_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)

st.set_page_config(page_title="Прогнозы цены", layout="centered")
st.title("Прогнозы цены")
st.caption(
    "Базовая выборка - июнь, новая - сентябрь. "
    "Готовые файлы уже открыты. Свой CSV можно поставить вместо любого из них."
)


def load_table(uploaded, example_path):
    if uploaded is None:
        frame = pd.read_csv(example_path)
        source = "пример из проекта"
    else:
        try:
            frame = pd.read_csv(uploaded)
        except Exception as error:
            st.error(f"Не удалось прочитать CSV: {error}")
            st.stop()
        source = uploaded.name
    if PRICE not in frame.columns:
        st.error("В CSV нужен столбец predicted_price.")
        st.stop()
    frame = frame.copy()
    frame[PRICE] = pd.to_numeric(frame[PRICE], errors="coerce")
    frame = frame.dropna(subset=[PRICE])
    if frame.empty:
        st.error("В столбце predicted_price нет чисел.")
        st.stop()
    return frame, source


def summary(series):
    return [
        f"{len(series)}",
        f"{series.mean():.1f}",
        f"{series.median():.1f}",
        f"{series.quantile(0.9):.1f}",
    ]


def distribution(frame, name):
    labels = [f"{left}–{right}" for left, right in zip(BIN_EDGES, BIN_EDGES[1:])] + ["500+"]
    groups = pd.cut(
        frame[PRICE].clip(lower=0),
        bins=BIN_EDGES + [float("inf")],
        labels=labels,
        right=False,
    )
    shares = groups.value_counts(normalize=True, sort=False)
    return pd.DataFrame({"Интервал": labels, "Доля": shares.to_numpy(), "Выборка": name})


def chart(frame, x_field, y_field, y_title, x_sort, height, y_format=None):
    y_encoding = alt.Y(y_field, title=y_title)
    if y_format:
        y_encoding = alt.Y(y_field, title=y_title, axis=alt.Axis(format=y_format))
    value_format = ".1%" if y_format == "%" else ".0f"
    return (
        alt.Chart(frame)
        .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X(x_field, title=None, sort=x_sort),
            y=y_encoding,
            color=alt.Color(
                "Выборка:N",
                title=None,
                scale=alt.Scale(domain=["Базовая", "Новая"], range=[COLORS["Базовая"], COLORS["Новая"]]),
            ),
            xOffset="Выборка:N",
            tooltip=[
                "Выборка:N",
                alt.Tooltip(x_field, title=""),
                alt.Tooltip(y_field, title=y_title, format=value_format),
            ],
        )
        .properties(height=height)
        .configure_axis(grid=False, labelColor="#5E5852", titleColor="#5E5852", labelLimit=140)
        .configure_legend(orient="top")
        .configure_view(stroke=None)
    )


left, right = st.columns(2)
with left:
    base_file = st.file_uploader(
        "Базовая выборка",
        type=["csv"],
        help="Столбец predicted_price обязателен. room_type нужен для графика по типу жилья.",
    )
with right:
    new_file = st.file_uploader(
        "Новая выборка",
        type=["csv"],
        help="Столбец predicted_price обязателен. room_type нужен для графика по типу жилья.",
    )

baseline, base_source = load_table(base_file, EXAMPLES["Базовая"])
current, new_source = load_table(new_file, EXAMPLES["Новая"])

count_label = f"{len(current):,}".replace(",", " ")
median_delta = current[PRICE].median() - baseline[PRICE].median()
mean_delta = current[PRICE].mean() - baseline[PRICE].mean()
m1, m2, m3 = st.columns(3)
m1.metric("Объектов в новой", count_label)
m2.metric("Медиана, £", f"{current[PRICE].median():.0f}", f"{median_delta:+.0f} к базовой", delta_color="off")
m3.metric("Среднее, £", f"{current[PRICE].mean():.0f}", f"{mean_delta:+.0f} к базовой", delta_color="off")
st.caption(f"Базовая: {base_source}. Новая: {new_source}.")

numbers = pd.DataFrame(
    {"Базовая": summary(baseline[PRICE]), "Новая": summary(current[PRICE])},
    index=["Объектов", "Среднее, £", "Медиана, £", "90-й перцентиль, £"],
)
st.table(numbers)

st.subheader("Распределение прогнозов")
st.caption("Доля объявлений в каждом интервале, поэтому разный размер выборок не мешает сравнению.")
shares = pd.concat(
    [distribution(baseline, "Базовая"), distribution(current, "Новая")],
    ignore_index=True,
)
st.altair_chart(
    chart(shares, "Интервал:N", "Доля:Q", "Доля объявлений", shares["Интервал"].unique().tolist(), 280, "%"),
    width="stretch",
)

st.subheader("Медиана по типу жилья")
if "room_type" in baseline.columns and "room_type" in current.columns:
    rows = []
    for name, frame in (("Базовая", baseline), ("Новая", current)):
        grouped = frame.groupby(frame["room_type"].map(lambda value: ROOM_LABELS.get(value, value)))[PRICE].median()
        for room, value in grouped.items():
            rows.append({"Тип": room, "Медиана": round(float(value)), "Выборка": name})
    by_room = pd.DataFrame(rows)
    room_chart = (
        alt.Chart(by_room)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            y=alt.Y("Тип:N", title=None, sort=ROOM_ORDER),
            x=alt.X("Медиана:Q", title="Медиана прогноза, £"),
            color=alt.Color(
                "Выборка:N",
                title=None,
                scale=alt.Scale(domain=["Базовая", "Новая"], range=[COLORS["Базовая"], COLORS["Новая"]]),
            ),
            yOffset="Выборка:N",
            tooltip=["Выборка:N", "Тип:N", alt.Tooltip("Медиана:Q", title="Медиана, £", format=".0f")],
        )
        .properties(height=260)
        .configure_axis(grid=False, labelColor="#5E5852", titleColor="#5E5852", labelLimit=220)
        .configure_legend(orient="top")
        .configure_view(stroke=None)
    )
    st.altair_chart(room_chart, width="stretch")
else:
    st.info("Для этого графика в обоих CSV нужен столбец room_type.")

st.divider()
st.subheader("Прогноз для одного объявления")
st.caption("Поля уже заполнены примером из README. Можно поменять их и нажать кнопку.")

if not MODEL_PATH.is_file():
    st.info("В папке проекта нет model.pkl. Сравнение выборок выше от этого не зависит.")
else:
    saved_model = load_saved_model()
    with st.form("one_listing"):
        left_fields, right_fields = st.columns(2)
        with left_fields:
            latitude = st.number_input("Широта", value=51.51, format="%.5f")
            longitude = st.number_input("Долгота", value=-0.12, format="%.5f")
            accommodates = st.number_input("Гостей", min_value=1, value=2, step=1)
            bathrooms = st.number_input("Ванных", min_value=0.0, value=1.0, step=0.5)
            bedrooms = st.number_input("Спален", min_value=0.0, value=1.0, step=1.0)
        with right_fields:
            beds = st.number_input("Кроватей", min_value=0.0, value=1.0, step=1.0)
            minimum_nights = st.number_input("Минимум ночей", min_value=1.0, value=1.0, step=1.0)
            neighbourhood = st.text_input("Район", "Westminster")
            property_type = st.text_input("Тип объекта", "Entire rental unit")
            room_type = st.selectbox(
                "Тип жилья",
                list(ROOM_LABELS),
                format_func=lambda key: ROOM_LABELS[key],
            )
        submitted = st.form_submit_button("Посчитать цену")

    if submitted:
        listing = pd.DataFrame([{
            "latitude": latitude,
            "longitude": longitude,
            "accommodates": accommodates,
            "bathrooms": bathrooms,
            "bedrooms": bedrooms,
            "beds": beds,
            "minimum_nights": minimum_nights,
            "neighbourhood_cleansed": neighbourhood,
            "property_type": property_type,
            "room_type": room_type,
        }])
        predicted = round(float(saved_model.predict(listing)[0]), 2)
        st.metric("Прогноз, £", f"{predicted:.2f}")
