import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Fast Food Nutrition Analysis", page_icon="🍔", layout="wide")
sns.set_theme(style="whitegrid")

NUTRITION = ["calories", "cal_fat", "total_fat", "sat_fat", "trans_fat",
             "cholesterol", "sodium", "total_carb", "fiber", "sugar",
             "protein", "vit_a", "vit_c", "calcium"]


@st.cache_data
def load_data():
    df = pd.read_csv("fastfood.csv")
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    for c in NUTRITION:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    missing = int(df[NUTRITION].isna().sum().sum())
    for c in NUTRITION:
        df[c] = df[c].fillna(df[c].median())
    return df.drop_duplicates(), missing


df, missing_filled = load_data()

st.title("🍔 Fast Food Nutrition Analysis")
st.caption("Python · Pandas · Matplotlib · Seaborn · Streamlit")

# Sidebar filters
st.sidebar.header("Filters")
chains = st.sidebar.multiselect("Restaurants", sorted(df.restaurant.unique()),
                                default=sorted(df.restaurant.unique()))
max_cal = st.sidebar.slider("Max calories", 0, int(df.calories.max()),
                            int(df.calories.max()))
view = df[df.restaurant.isin(chains) & (df.calories <= max_cal)]

# Top numbers
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Items", len(view))
c2.metric("Missing values imputed", missing_filled)
c3.metric("Avg calories", f"{view.calories.mean():.0f}")
c4.metric("Avg sodium (mg)", f"{view.sodium.mean():.0f}")
c5.metric("Avg sugar (g)", f"{view.sugar.mean():.1f}")

tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "By chain", "Healthier menus", "Data"])

with tab1:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, col, color in zip(axes.ravel(),
                              ["calories", "sugar", "sodium", "cholesterol"],
                              ["#e4572e", "#f3a712", "#29335c", "#669bbc"]):
        sns.histplot(view[col], bins=30, kde=True, color=color, ax=ax)
        ax.axvline(view[col].median(), color="black", ls="--")
        ax.set_title(f"Distribution of {col}")
    plt.tight_layout()
    st.pyplot(fig)

with tab2:
    metric = st.selectbox("Metric", ["calories", "sugar", "sodium", "cholesterol"])
    avg = view.groupby("restaurant")[metric].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=avg.values, y=avg.index, hue=avg.index,
                palette="RdYlGn_r", legend=False, ax=ax)
    ax.set_xlabel(f"Average {metric}")
    st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=view, x="restaurant", y=metric, ax=ax)
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)

with tab3:
    st.write("A chain counts as **healthier-menu** if its share of items under "
             "the calorie cutoff is above the median across chains.")
    cutoff = st.slider("Low-calorie cutoff", 200, 600, 400, step=50)
    chain = (df.groupby("restaurant")
               .agg(avg_calories=("calories", "mean"), items=("item", "count")))
    chain["pct_low"] = df.assign(low=df.calories < cutoff).groupby("restaurant")["low"].mean() * 100
    med = chain.pct_low.median()
    healthy = chain[chain.pct_low >= med]
    others = chain[chain.pct_low < med]
    h = np.average(healthy.avg_calories, weights=healthy["items"])
    o = np.average(others.avg_calories, weights=others["items"])
    diff = (o - h) / o * 100

    a, b, c = st.columns(3)
    a.metric("Healthier-menu chains", f"{h:.0f} cal/item")
    b.metric("Other chains", f"{o:.0f} cal/item")
    c.metric("Difference", f"{diff:.1f}% fewer")
    st.write("Healthier chains:", ", ".join(healthy.index))
    st.write("Other chains:", ", ".join(others.index))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["Healthier", "Others"], [h, o], color=["#2a9d8f", "#e76f51"])
    ax.set_ylabel("Avg calories per item")
    st.pyplot(fig)

with tab4:
    st.dataframe(view)
    st.download_button("Download cleaned data (CSV)",
                       df.to_csv(index=False), "fastfood_cleaned.csv", "text/csv")