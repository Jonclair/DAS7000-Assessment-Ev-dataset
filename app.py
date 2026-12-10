import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="EV Adoption in Washington", layout="wide")

COLORS = {"BEV": "#2F6BA8", "PHEV": "#C9651B"}


@st.cache_data
def load_data():
    data = pd.read_csv("ev_clean_wa.csv.gz")
    data["Legislative District"] = data["Legislative District"].astype("Int64")
    return data


@st.cache_data
def utilities_long():
    u = load_data()[["DOL Vehicle ID", "Electric Utility"]]
    u = u.assign(Utility=u["Electric Utility"].str.split(r"\|+", regex=True)).explode("Utility")
    u["Utility"] = u["Utility"].str.strip()
    return u[u["Utility"].notna() & (u["Utility"] != "")][["DOL Vehicle ID", "Utility"]]


df = load_data()


def show(fig, columns):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    st.plotly_chart(fig)
    st.caption("Columns used: " + columns)


def by_year_table(d):
    t = d.groupby(["Model Year", "Vehicle Type"]).size().unstack(fill_value=0)
    for c in ["BEV", "PHEV"]:
        if c not in t:
            t[c] = 0
    t["Total"] = t["BEV"] + t["PHEV"]
    t["BEV share %"] = t["BEV"] / t["Total"] * 100
    t["YoY growth %"] = t["Total"].pct_change() * 100
    return t.reset_index()


def hhi_by_year(d):
    s = d.groupby(["Model Year", "Make"]).size()
    share = s / s.groupby(level=0).transform("sum") * 100
    return (share ** 2).groupby(level=0).sum().rename("HHI").reset_index()


def make_share_by_year(d, n=6):
    top = d["Make"].value_counts().head(n).index
    g = d.assign(Group=d["Make"].where(d["Make"].isin(top), "OTHER"))
    g = g.groupby(["Model Year", "Group"]).size().reset_index(name="n")
    g["Share %"] = g["n"] / g.groupby("Model Year")["n"].transform("sum") * 100
    return g


def cramers_v(table):
    obs = table.values.astype(float)
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / obs.sum()
    chi2 = ((obs - exp) ** 2 / exp).sum()
    return float(np.sqrt(chi2 / (obs.sum() * (min(obs.shape) - 1))))


def apply_filters(d, years, types, makes, counties, no_tesla):
    m = d["Model Year"].between(*years) & d["Vehicle Type"].isin(types)
    if makes:
        m &= d["Make"].isin(makes)
    if counties:
        m &= d["County"].isin(counties)
    if no_tesla:
        m &= d["Make"] != "TESLA"
    return d[m]


def share_of_top(series, n):
    return series.value_counts(normalize=True).head(n).sum() * 100


def scenario_row(label, d):
    t = by_year_table(d)
    h = hhi_by_year(d)
    return {
        "Scenario": label,
        "Vehicles": f"{len(d):,}",
        "BEV share %": round((d["Vehicle Type"] == "BEV").mean() * 100, 1),
        "BEV share, last year %": round(t["BEV share %"].iloc[-1], 1),
        "Peak model year": int(t.loc[t["Total"].idxmax(), "Model Year"]),
        "Top make share %": round(share_of_top(d["Make"], 1), 1),
        "HHI, last year": round(h["HHI"].iloc[-1]),
        "Top 3 counties share %": round(share_of_top(d["County"], 3), 1),
    }


page = st.sidebar.radio(
    "Dashboard section", ["1. Overview", "2. Visualisations", "3. Business questions"]
)

if page != "1. Overview":
    st.sidebar.header("Filters")
    years = st.sidebar.slider("Model year", 1999, 2027, (2012, 2026))
    types = st.sidebar.multiselect("Vehicle type", ["BEV", "PHEV"], ["BEV", "PHEV"])
    makes = st.sidebar.multiselect("Make (empty = all)", sorted(df["Make"].unique()))
    counties = st.sidebar.multiselect("County (empty = all)", sorted(df["County"].unique()))
    st.sidebar.header("Sensitivity switches")
    no_tesla = st.sidebar.checkbox("Exclude Tesla")
    all_util = st.sidebar.checkbox("Count every utility, not just the first listed")
    d = apply_filters(df, years, types, makes, counties, no_tesla)

st.title("Electric Vehicle Adoption in Washington State")

if page == "1. Overview":
    st.info(
        "This dashboard explores the cleaned Washington Electric Vehicle Population dataset "
        "to help a regional charging-network planner decide where and what to invest in. "
        "It describes vehicles currently on the register by model year. It is not a forecast "
        "of future demand and does not represent vehicle sales."
    )
    st.header("1. Overview")
    st.markdown(
        "**How this dashboard is organised**\n\n"
        "- **1. Overview:** what the dashboard is for, what the dataset contains, and how it was cleaned.\n"
        "- **2. Visualisations:** the charts, grouped by business question, each with the columns used.\n"
        "- **3. Business questions:** the findings from the charts, what they mean for the business, "
        "sensitivity tests and limitations."
    )
    st.markdown(
        "**Business questions**\n\n"
        "- **BQ1:** Is EV adoption growing, and is the BEV vs PHEV mix changing?\n"
        "- **BQ2:** Which manufacturers dominate, and is the market becoming more or less concentrated?\n"
        "- **BQ3:** Where is demand concentrated (county, city, utility)?"
    )

    st.subheader("Dataset at a glance")
    c = st.columns(5)
    c[0].metric("Vehicles", f"{len(df):,}")
    c[1].metric("Columns", df.shape[1])
    c[2].metric("Model years", f"{df['Model Year'].min()} to {df['Model Year'].max()}")
    c[3].metric("Counties", df["County"].nunique())
    c[4].metric("Makes", df["Make"].nunique())

    p = st.columns(4)
    p[0].metric("Battery electric (BEV) share", f"{(df['Vehicle Type'] == 'BEV').mean() * 100:.1f}%")
    top_make = df["Make"].value_counts()
    p[1].metric(f"Top make: {top_make.index[0].title()}", f"{top_make.iloc[0] / len(df) * 100:.1f}%")
    top_cty = df["County"].value_counts()
    p[2].metric(f"Top county: {top_cty.index[0]}", f"{top_cty.iloc[0] / len(df) * 100:.1f}%")
    p[3].metric("Vehicles with a recorded range", f"{df['Range Recorded'].mean() * 100:.1f}%")

    rows = st.selectbox("Number of rows to preview", [5, 10, 20, 50, 100])
    st.dataframe(df.head(rows))

    st.subheader("Data dictionary (key columns)")
    dictionary = pd.DataFrame(
        [
            ("Model Year", "Model year of the vehicle (not the year it was registered)"),
            ("Make, Model", "Manufacturer and model"),
            ("Vehicle Type", "BEV (battery electric) or PHEV (plug-in hybrid)"),
            ("Electric Range", "Rated miles on electric power; blank where never recorded"),
            ("Range Recorded", "True where a range value exists"),
            ("CAFV Status", "Clean Alternative Fuel Vehicle eligibility: Eligible, Not eligible, Unknown"),
            ("County, City, Postal Code", "Where the vehicle is registered"),
            ("Longitude, Latitude", "Coordinates parsed from the vehicle location"),
            ("Electric Utility, Primary Utility", "Utilities serving the address, and the first listed"),
            ("Utility Count", "Number of utilities listed for the vehicle"),
            ("Trend Window", "True for model years 2012 to 2026"),
            ("DOL Vehicle ID", "Unique vehicle identifier"),
        ],
        columns=["Column", "Meaning"],
    )
    st.table(dictionary.set_index("Column"))

    st.subheader("Data coverage: how much of the range data exists?")
    cov = df.groupby(["Model Year", "Vehicle Type"])["Range Recorded"].mean().mul(100).reset_index()
    cov = cov[cov["Model Year"] >= 2012]
    fig = px.line(cov, x="Model Year", y="Range Recorded", color="Vehicle Type", markers=True,
                  color_discrete_map=COLORS, labels={"Range Recorded": "% with a recorded range"},
                  title="Share of vehicles with a recorded Electric Range, by model year")
    fig.update_yaxes(range=[0, 105])
    show(fig, "Model Year, Vehicle Type, Range Recorded")
    st.write(
        "Range is recorded for almost every vehicle up to model year 2020 but for very few BEVs after that. "
        "Range therefore cannot be compared across model years, so none of the business questions use it."
    )

    st.header("Data cleaning process")
    t1, t2, t3, t4 = st.tabs(["Before and after", "Step by step", "Decision log", "Validation checks"])
    with t1:
        id_cols = ["Postal Code", "Legislative District", "GEOID 2020"]
        case_diff = df["City"].nunique() - df["City"].astype("string").str.strip().str.upper().nunique()
        ba = pd.DataFrame({
            "Measure": ["Rows", "Rows outside Washington", "Electric Range = 0", "Electric Range missing",
                        "Missing Legislative District", "Missing coordinates",
                        "City names differing only by capitalisation", "Identifier columns stored as decimals"],
            "Before cleaning": ["300,142", "789", "197,085", "35", "790", "24", "2", "3"],
            "After cleaning": [
                f"{len(df):,}", f"{int((df['State'] != 'WA').sum()):,}",
                f"{int((df['Electric Range'] == 0).sum()):,}", f"{int(df['Electric Range'].isna().sum()):,}",
                f"{int(df['Legislative District'].isna().sum()):,}", f"{int(df['Latitude'].isna().sum()):,}",
                str(case_diff), str(sum(df[c].dtype == "float64" for c in id_cols)),
            ],
        })
        st.table(ba.set_index("Measure"))
        st.caption("Zeros in Electric Range became missing values, so the missing count rises as the zeros fall.")
    with t2:
        steps = pd.DataFrame([
            ("1. Rename columns", "Shortened three column names.", "No values changed.", "Easier to use in code and dashboards."),
            ("2. Standardise text", "Removed spaces; upper case for make and model, title case for city and county.",
             "Unique cities fell from 934 to 932.", "The same place or make must not be counted twice."),
            ("3. Electric Range", "Converted zeros to missing and added a Range Recorded flag.",
             "197,085 zeros became missing.", "Zero means not recorded; averaging it would understate range."),
            ("4. Identifier columns", "Stored postal code, district, GEOID and vehicle ID as whole numbers or text.",
             "Three columns no longer stored as decimals.", "They are labels, not quantities."),
            ("5. Flag out-of-state rows", "Added an Is WA flag.", "789 rows outside Washington.",
             "Lets out-of-state rows be handled separately."),
            ("6. Trend window", "Flagged model years 2012 to 2026.", "1,611 rows fall outside the window.",
             "Sparse early years and the partial 2027 year distort trends."),
            ("7. Parse coordinates", "Extracted longitude and latitude and checked them against Washington's boundaries.",
             "All inside the boundary; 9 rows have none.", "Needed for the map."),
            ("8. Split utilities", "Split the utility text into a list; kept the first listed as Primary Utility.",
             "224,514 vehicles list more than one utility.", "Avoids counting each combination as a separate utility."),
            ("9. Short labels", "Created Vehicle Type and CAFV Status labels.", "No missing labels.",
             "Easier to read in charts and filters."),
            ("10. Washington only", "Kept Washington rows for the main analysis.", "300,142 rows became 299,353.",
             "Out-of-state rows are 0.26% of the data."),
        ], columns=["Step", "What was done", "Result", "Why"])
        st.table(steps.set_index("Step"))
    with t3:
        log = pd.DataFrame([
            ("Electric Range", "65.7% of rows had range = 0, all BEVs, starting at model year 2021.",
             "Zeros became missing; no range trend beyond 2020.", "Zeros mean not recorded."),
            ("Geography", "789 rows outside Washington; 15 missing county, city and utility.",
             "Main analysis is Washington only.", "They are 0.26% of the data."),
            ("Model year", "Few vehicles before 2012; 2027 looks incomplete.",
             "Trend window of 2012 to 2026.", "Partial years distort trends."),
            ("Electric Utility", "75% of rows list several utilities.",
             "Main analysis uses the first listed.", "Avoids double counting; the other rule is a switch."),
            ("PHEV range outliers", "1,291 flagged; 1,289 are the BMW i3 (72 to 153 miles).",
             "Kept them.", "Genuine values from one real model."),
            ("Duplicates", "None found.", "No change.", "Nothing to remove."),
        ], columns=["Area", "What I found", "What I changed", "Why"])
        st.table(log.set_index("Area"))
    with t4:
        checks = [
            ("No duplicate vehicle IDs", df["DOL Vehicle ID"].is_unique),
            ("No zero Electric Range values", bool((df["Electric Range"].dropna() > 0).all())),
            ("Vehicle Type is only BEV or PHEV", bool(df["Vehicle Type"].isin(["BEV", "PHEV"]).all())),
            ("No missing County or Primary Utility", bool(df["County"].notna().all() and df["Primary Utility"].notna().all())),
            ("All rows are in Washington", bool((df["State"] == "WA").all())),
        ]
        st.table(pd.DataFrame([(n, "Passed" if ok else "Failed") for n, ok in checks],
                              columns=["Check", "Result"]).set_index("Check"))

elif d.empty:
    st.warning("No vehicles match the current filters. Widen the selection in the sidebar.")

elif page == "2. Visualisations":
    st.header("2. Visualisations")
    k = st.columns(4)
    k[0].metric("Vehicles in selection", f"{len(d):,}")
    k[1].metric("BEV share", f"{(d['Vehicle Type'] == 'BEV').mean() * 100:.1f}%")
    k[2].metric("Top make", f"{d['Make'].value_counts().index[0].title()} "
                f"{d['Make'].value_counts(normalize=True).iloc[0] * 100:.1f}%")
    k[3].metric("Top county", f"{d['County'].value_counts().index[0]} "
                f"{d['County'].value_counts(normalize=True).iloc[0] * 100:.1f}%")
    b1, b2, b3 = st.tabs(["BQ1: Growth and mix", "BQ2: Market concentration", "BQ3: Geography and utilities"])

    with b1:
        t = by_year_table(d)
        fig = px.bar(t.melt(id_vars="Model Year", value_vars=["BEV", "PHEV"], var_name="Vehicle Type", value_name="Vehicles"),
                     x="Model Year", y="Vehicles", color="Vehicle Type", color_discrete_map=COLORS,
                     title="Vehicles on the register by model year and type")
        show(fig, "Model Year, Vehicle Type")
        fig = px.line(t, x="Model Year", y="BEV share %", markers=True, title="BEV share by model year")
        fig.update_yaxes(range=[0, 100])
        fig.update_traces(line_color=COLORS["BEV"])
        show(fig, "Model Year, Vehicle Type")
        fig = px.bar(t.dropna(subset=["YoY growth %"]), x="Model Year", y="YoY growth %",
                     title="Year-on-year change in vehicles, by model year")
        fig.update_traces(marker_color=COLORS["BEV"])
        show(fig, "Model Year (counts compared with the previous model year)")
        tesla = d.assign(Group=np.where(d["Make"] == "TESLA", "Tesla", "All other makes"))
        tg = tesla.groupby(["Model Year", "Group"]).size().reset_index(name="Vehicles")
        fig = px.bar(tg, x="Model Year", y="Vehicles", color="Group", barmode="group",
                     title="Tesla compared with all other makes")
        show(fig, "Model Year, Make")

    with b2:
        mk = d["Make"].value_counts().head(10).reset_index()
        mk.columns = ["Make", "Vehicles"]
        mk["Share %"] = (mk["Vehicles"] / len(d) * 100).round(1)
        fig = px.bar(mk.iloc[::-1], x="Vehicles", y="Make", orientation="h", text="Share %",
                     title="Top 10 makes (label shows % of vehicles in the selection)")
        fig.update_traces(marker_color=COLORS["BEV"])
        show(fig, "Make")
        ms = make_share_by_year(d)
        fig = px.bar(ms, x="Model Year", y="Share %", color="Group", title="Make share by model year (top 6 makes plus other)")
        show(fig, "Model Year, Make")
        fig = px.line(hhi_by_year(d), x="Model Year", y="HHI", markers=True,
                      title="Market concentration (HHI) by model year; higher means more concentrated")
        fig.update_traces(line_color=COLORS["PHEV"])
        show(fig, "Model Year, Make (sum of squared make shares)")
        mm = d.groupby(["Make", "Model", "Vehicle Type"]).size().reset_index(name="Vehicles")
        mm["Label"] = mm["Make"].str.title() + " " + mm["Model"].str.title()
        top = mm.groupby("Label")["Vehicles"].sum().nlargest(15).index.tolist()
        fig = px.bar(mm[mm["Label"].isin(top)], x="Vehicles", y="Label", color="Vehicle Type", orientation="h",
                     color_discrete_map=COLORS, category_orders={"Label": top[::-1]}, title="Top 15 models")
        show(fig, "Make, Model, Vehicle Type")
        top8 = d["Make"].value_counts().head(8).index
        hm = d[d["Make"].isin(top8)].groupby(["Make", "Model Year"]).size().unstack(fill_value=0).loc[top8]
        fig = px.imshow(hm, aspect="auto", color_continuous_scale="Blues", labels=dict(color="Vehicles"),
                        title="Vehicles by make and model year (top 8 makes)")
        show(fig, "Make, Model Year")

    with b3:
        cty = d["County"].value_counts().head(15).reset_index()
        cty.columns = ["County", "Vehicles"]
        cty["Share %"] = (cty["Vehicles"] / len(d) * 100).round(1)
        fig = px.bar(cty.iloc[::-1], x="Vehicles", y="County", orientation="h", text="Share %",
                     title="Top 15 counties (label shows % of vehicles in the selection)")
        fig.update_traces(marker_color=COLORS["BEV"])
        show(fig, "County")
        cum = cty.assign(**{"Cumulative share %": cty["Share %"].cumsum()})
        fig = px.line(cum, x="County", y="Cumulative share %", markers=True,
                      title="Cumulative share of vehicles across the top counties")
        fig.update_yaxes(range=[0, 100])
        show(fig, "County")
        agg = d.assign(bev=d["Vehicle Type"] == "BEV").groupby("Postal Code").agg(
            Vehicles=("DOL Vehicle ID", "size"), Latitude=("Latitude", "mean"), Longitude=("Longitude", "mean"),
            City=("City", "first"), bev=("bev", "mean")).reset_index().dropna(subset=["Latitude", "Longitude"])
        agg["BEV share %"] = (agg["bev"] * 100).round(1)
        fig = px.scatter_map(agg, lat="Latitude", lon="Longitude", size="Vehicles", color="BEV share %",
                             hover_name="City", hover_data={"Postal Code": True, "Vehicles": True},
                             zoom=6, size_max=28, height=520, color_continuous_scale="Viridis",
                             map_style="carto-positron", title="Vehicles by postal code (bubble size) and BEV share (colour)")
        show(fig, "Postal Code, Latitude, Longitude, Vehicle Type")
        top10 = d["County"].value_counts().head(10).index.tolist()
        g = d[d["County"].isin(top10)].groupby(["County", "Vehicle Type"]).size().reset_index(name="n")
        g["Share %"] = g["n"] / g.groupby("County")["n"].transform("sum") * 100
        fig = px.bar(g, x="Share %", y="County", color="Vehicle Type", orientation="h", color_discrete_map=COLORS,
                     category_orders={"County": top10[::-1]}, title="BEV and PHEV mix in the 10 largest counties")
        show(fig, "County, Vehicle Type")
        pivot = g.pivot(index="County", columns="Vehicle Type", values="n").fillna(0)
        if pivot.shape[1] == 2 and pivot.shape[0] > 1:
            st.caption(f"Strength of the link between county and vehicle type (Cramér's V): {cramers_v(pivot):.3f} "
                       "(0 means no link, 1 means a perfect link).")
        city = d["City"].value_counts().head(15).reset_index()
        city.columns = ["City", "Vehicles"]
        fig = px.bar(city.iloc[::-1], x="Vehicles", y="City", orientation="h", title="Top 15 cities")
        fig.update_traces(marker_color=COLORS["BEV"])
        show(fig, "City")
        if all_util:
            ul = utilities_long()
            uc = ul[ul["DOL Vehicle ID"].isin(d["DOL Vehicle ID"])]["Utility"].value_counts()
            rule = "every utility counted"
        else:
            uc = d["Primary Utility"].value_counts()
            rule = "first listed utility only"
        ut = uc.head(10).reset_index()
        ut.columns = ["Utility", "Vehicles"]
        fig = px.bar(ut.iloc[::-1], x="Vehicles", y="Utility", orientation="h", title=f"Top 10 utilities ({rule})")
        fig.update_traces(marker_color=COLORS["PHEV"])
        show(fig, "Electric Utility, Primary Utility")

else:
    st.header("3. Business questions")
    st.caption("Numbers below update with the filters and sensitivity switches in the sidebar.")
    t = by_year_table(d)
    first, last = t.iloc[0], t.iloc[-1]
    peak = t.loc[t["Total"].idxmax()]
    h = hhi_by_year(d)
    mk = d["Make"].value_counts(normalize=True) * 100
    ms = d.assign(T=d["Make"] == mk.index[0]).groupby("Model Year")["T"].mean() * 100
    cty = d["County"].value_counts(normalize=True) * 100
    city = d["City"].value_counts(normalize=True) * 100
    ul = utilities_long()
    util_first = d["Primary Utility"].value_counts(normalize=True) * 100
    util_all = ul[ul["DOL Vehicle ID"].isin(d["DOL Vehicle ID"])]["Utility"].value_counts(normalize=True) * 100
    move = lambda a, b: "rose" if b > a else ("fell" if b < a else "did not change")
    hmin = h.loc[h["HHI"].idxmin()]
    hhi_note = (
        f"- HHI was lowest in model year **{int(hmin['Model Year'])}** (**{hmin['HHI']:,.0f}**), so the last model "
        "year alone can give a misleading picture of the trend; the sensitivity table below tests this.\n"
        if int(hmin["Model Year"]) != int(h["Model Year"].iloc[-1]) else ""
    )
    prev_share = f" (it was {ms.iloc[-2]:.1f}% in the model year before)" if len(ms) > 1 else ""

    st.subheader("BQ1: Is EV adoption growing, and is the BEV vs PHEV mix changing?")
    st.markdown(
        f"**Visuals:** vehicles by model year and type, BEV share, year-on-year change, Tesla vs other makes.\n\n"
        f"**Findings**\n"
        f"- The selection holds **{len(d):,}** vehicles, with a peak model year of **{int(peak['Model Year'])}** "
        f"({int(peak['Total']):,} vehicles).\n"
        f"- BEV share {move(first['BEV share %'], last['BEV share %'])} from **{first['BEV share %']:.1f}%** "
        f"in {int(first['Model Year'])} to **{last['BEV share %']:.1f}%** in {int(last['Model Year'])}.\n"
        f"- The latest model year changed by **{last['YoY growth %']:.1f}%** compared with the one before.\n\n"
        "**What it means:** BEVs generally depend more on public fast charging than PHEVs, so a high or rising BEV "
        "share points to demand for faster charging capacity. Counts for the newest model years may be incomplete, "
        "so a fall after the peak is not, on its own, evidence of falling demand.\n\n"
        "**Action:** plan charging capacity for a BEV-led fleet and revisit the numbers as newer model years mature."
    )

    st.subheader("BQ2: Which makes dominate, and is the market becoming more or less concentrated?")
    st.markdown(
        f"**Visuals:** top makes, make share by model year, HHI, top models, make by model year heatmap.\n\n"
        f"**Findings**\n"
        f"- **{mk.index[0].title()}** is the largest make with **{mk.iloc[0]:.1f}%** of the selection; the top 3 makes "
        f"hold **{mk.head(3).sum():.1f}%**.\n"
        f"- Its share {move(ms.iloc[0], ms.iloc[-1])} from {ms.iloc[0]:.1f}% in model year {ms.index[0]} to "
        f"{ms.iloc[-1]:.1f}% in {ms.index[-1]}{prev_share}.\n"
        f"- HHI {move(h['HHI'].iloc[0], h['HHI'].iloc[-1])} from **{h['HHI'].iloc[0]:,.0f}** to "
        f"**{h['HHI'].iloc[-1]:,.0f}**; a lower HHI means a less concentrated market.\n"
        f"{hhi_note}\n"
        "**What it means:** when one make holds a large share, its customers' charging needs and connector "
        "choices shape the market. A falling HHI means a more mixed fleet that charging sites must serve.\n\n"
        "**Action:** make sure sites support the connector types used by the leading makes, and track how the mix "
        "changes in newer model years."
    )

    st.subheader("BQ3: Where is demand concentrated?")
    st.markdown(
        f"**Visuals:** top counties, cumulative share, postal-code map, BEV/PHEV mix by county, top cities, utilities.\n\n"
        f"**Findings**\n"
        f"- **{cty.index[0]}** County holds **{cty.iloc[0]:.1f}%** of the selection; the top 3 counties hold "
        f"**{cty.head(3).sum():.1f}%**.\n"
        f"- The largest city is **{city.index[0]}** ({city.iloc[0]:.1f}%).\n"
        f"- The largest utility serves **{util_first.iloc[0]:.1f}%** of vehicles if only the first listed utility is "
        f"counted, and **{util_all.iloc[0]:.1f}%** if every utility is counted.\n\n"
        "**What it means:** a high share for the top counties means a small number of areas drive most grid and "
        "charger needs, and the remaining counties have much lower volumes. Counts are not per person, "
        "so a low count in a small county does not show a gap in provision.\n\n"
        "**Action:** prioritise capacity where volumes are highest and add population data before judging gaps."
    )

    st.header("Sensitivity analysis")
    st.write("Each row changes one assumption in the main analysis (all makes, 2012 to 2026, Washington only).")
    base = df[df["Model Year"].between(2012, 2026)]
    sens = pd.DataFrame([
        scenario_row("Main: 2012 to 2026", base),
        scenario_row("Shorter window: 2015 to 2025", df[df["Model Year"].between(2015, 2025)]),
        scenario_row("Drop partial year: 2012 to 2025", df[df["Model Year"].between(2012, 2025)]),
        scenario_row("All model years", df),
        scenario_row("Excluding Tesla", base[base["Make"] != "TESLA"]),
    ])
    st.table(sens.set_index("Scenario"))

    st.header("Executive Challenge")
    claim = st.selectbox("Management believes that...", [
        "the growth is driven by Tesla",
        "the demand is only in the top county",
        "PHEVs are disappearing",
    ])
    if claim.startswith("the growth"):
        a, b = by_year_table(base), by_year_table(base[base["Make"] != "TESLA"])
        pa, pb = a.loc[a["Total"].idxmax(), "Model Year"], b.loc[b["Total"].idxmax(), "Model Year"]
        tshare = (base["Make"] == "TESLA").mean() * 100
        st.write(
            f"Tesla accounts for {tshare:.1f}% of vehicles in the window. The peak model year is {int(pa)} with Tesla "
            f"and {int(pb)} without it, and BEV share is {a['BEV share %'].iloc[-1]:.1f}% with Tesla and "
            f"{b['BEV share %'].iloc[-1]:.1f}% without in the last model year. "
            + ("The conclusion changes: Tesla shapes the timing of the peak." if pa != pb else
               "The timing of the peak does not change, so growth is not driven by Tesla alone.")
        )
    elif claim.startswith("the demand"):
        c = base["County"].value_counts()
        rest = base[base["County"] != c.index[0]]
        st.write(
            f"{c.index[0]} County holds {c.iloc[0] / len(base) * 100:.1f}% of vehicles, so "
            f"{100 - c.iloc[0] / len(base) * 100:.1f}% ({len(rest):,} vehicles) are in the other "
            f"{rest['County'].nunique()} counties. The next three counties hold "
            f"{rest['County'].value_counts(normalize=True).head(3).sum() * 100:.1f}% of that remainder. "
            + ("Demand is concentrated, but most vehicles are outside this county."
               if len(rest) > len(base) / 2 else "Most vehicles are in this county.")
        )
    else:
        pt = by_year_table(base)
        ph = pt["PHEV"] / pt["Total"] * 100
        st.write(
            f"PHEVs were {ph.iloc[0]:.1f}% of vehicles in model year {int(pt['Model Year'].iloc[0])} and "
            f"{ph.iloc[-1]:.1f}% in {int(pt['Model Year'].iloc[-1])}. Their highest count was in model year "
            f"{int(pt.loc[pt['PHEV'].idxmax(), 'Model Year'])}. "
            + ("Their share has fallen, but they remain part of the market." if ph.iloc[-1] < ph.iloc[0] else
               "Their share has not fallen over the window.")
        )

    st.header("Limitations")
    st.markdown(
        "- Counts are by model year, not by registration or sale year.\n"
        "- Only vehicles currently on the Washington register are included, and the newest model years may be incomplete.\n"
        "- Electric Range is missing for most BEVs from 2021 onwards, so no range conclusions are drawn.\n"
        "- Counts are not per person, so geographic gaps cannot be judged without population data.\n"
        "- Where a vehicle lists several utilities, the first is used unless the sensitivity switch is on."
    )
