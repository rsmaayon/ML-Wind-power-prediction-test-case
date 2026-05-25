"""
Wind Turbine SCADA – Interactive Dash Demo
Each step is its own tab; run them independently on demand.
"""

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ── Colour palette ────────────────────────────────────────────────────────────
BG     = "#0d1117"
CARD   = "#161b22"
BORDER = "#30363d"
ACCENT = "#58a6ff"
GREEN  = "#3fb950"
YELLOW = "#d29922"
RED    = "#f85149"
TEXT   = "#e6edf3"
MUTED  = "#8b949e"

# ── Theme helper ──────────────────────────────────────────────────────────────
_BASE = dict(
    paper_bgcolor=CARD, plot_bgcolor=CARD,
    font=dict(color=TEXT, family="Inter, sans-serif"),
    legend=dict(bgcolor=CARD, bordercolor=BORDER),
    colorway=[ACCENT, GREEN, YELLOW, RED, "#bc8cff", "#ff7b72"],
)

def th(fig, **kw):
    """Apply dark theme without any kwarg conflicts."""
    fig.update_layout(**{**_BASE, **kw})
    fig.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER)
    fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER)
    return fig

# ── UI helpers ────────────────────────────────────────────────────────────────
def card(*children, style=None):
    s = dict(background=CARD, border=f"1px solid {BORDER}",
             borderRadius="10px", padding="22px", marginBottom="16px")
    if style:
        s.update(style)
    return html.Div(list(children), style=s)

def run_btn(bid, label="▶  Run This Step"):
    return dbc.Button(label, id=bid,
                      style=dict(background=ACCENT, border="none", fontWeight=700,
                                 borderRadius="6px", fontSize="13px", padding="8px 20px"))

def badge(msg, color=GREEN):
    return html.Span(msg,
                     style=dict(background=color, color="#000", borderRadius="4px",
                                padding="3px 10px", fontSize="12px", fontWeight=700,
                                marginLeft="10px"))

def kpi(label, value, color=ACCENT):
    return html.Div([
        html.Div(label, style=dict(color=MUTED, fontSize="11px", marginBottom="3px")),
        html.Div(value, style=dict(color=color, fontSize="22px", fontWeight=700)),
    ], style=dict(background=BG, border=f"1px solid {BORDER}", borderRadius="8px",
                  padding="14px 18px", minWidth="130px"))

def graph(fig):
    return dcc.Graph(figure=fig, config=dict(displayModeBar=False))

def err_block(e):
    import traceback
    return html.Pre(traceback.format_exc(),
                    style=dict(color=RED, fontSize="11px", whiteSpace="pre-wrap"))

# ── App ───────────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
                suppress_callback_exceptions=True,
                title="🌪️ Wind Turbine ML Demo")
server = app.server

_TS  = dict(background=CARD, color=MUTED, border=f"1px solid {BORDER}",
            borderRadius="6px 6px 0 0", padding="10px 20px", fontWeight=600, fontSize="13px")
_TSS = {**_TS, "color": ACCENT, "borderBottom": f"2px solid {ACCENT}", "background": BG}

app.layout = html.Div(
    style=dict(background=BG, minHeight="100vh", color=TEXT, fontFamily="Inter, sans-serif"),
    children=[
        html.Div([
            html.H1("🌪️ Wind Turbine SCADA — ML Demo",
                    style=dict(margin=0, fontSize="24px", fontWeight=800)),
            html.P("Step-by-step analysis · click ▶ in each tab to run independently",
                   style=dict(margin="4px 0 0", color=MUTED, fontSize="12px")),
        ], style=dict(background=CARD, borderBottom=f"1px solid {BORDER}", padding="18px 32px")),

        html.Div(style=dict(padding="20px 32px"), children=[
            dcc.Tabs(id="tabs", value="tab-load",
                     colors=dict(background=BG, primary=ACCENT, border=BORDER),
                     children=[
                dcc.Tab(label="① Data Loading",  value="tab-load",  style=_TS, selected_style=_TSS),
                dcc.Tab(label="② EDA",           value="tab-eda",   style=_TS, selected_style=_TSS),
                dcc.Tab(label="③ Feature Eng.",  value="tab-feat",  style=_TS, selected_style=_TSS),
                dcc.Tab(label="④ ML Baseline",   value="tab-ml",    style=_TS, selected_style=_TSS),
                dcc.Tab(label="⑤ RNN / LSTM",    value="tab-rnn",   style=_TS, selected_style=_TSS),
                dcc.Tab(label="⑥ Evaluation",    value="tab-eval",  style=_TS, selected_style=_TSS),
            ]),
            html.Div(id="tab-content",
                     style=dict(background=CARD, border=f"1px solid {BORDER}",
                                 borderTop="none", borderRadius="0 0 10px 10px", padding="26px")),
        ]),

        dcc.Store(id="store-raw"),
        dcc.Store(id="store-features"),
        dcc.Store(id="store-ml"),
        dcc.Store(id="store-rnn"),
    ]
)

@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab(t):
    return {"tab-load": _lay_load, "tab-eda": _lay_eda, "tab-feat": _lay_feat,
            "tab-ml": _lay_ml, "tab-rnn": _lay_rnn, "tab-eval": _lay_eval}[t]()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 – DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════
def _lay_load():
    return html.Div([
        card(
            html.H5("📂 Load Dataset", style=dict(color=ACCENT, marginBottom="14px")),
            html.Div([
                dbc.Input(id="csv-path", value="T1.csv", type="text",
                          placeholder="Full path to T1.csv …",
                          style=dict(background=BG, color=TEXT, border=f"1px solid {BORDER}",
                                     borderRadius="6px", width="460px", marginRight="10px")),
                run_btn("btn-load", "▶  Load Data"),
                html.Span(id="load-status"),
            ], style=dict(display="flex", alignItems="center", flexWrap="wrap", gap="6px")),
        ),
        html.Div(id="load-output"),
    ])

@app.callback(
    Output("store-raw",   "data"),
    Output("load-status", "children"),
    Output("load-output", "children"),
    Input("btn-load",     "n_clicks"),
    State("csv-path",     "value"),
    prevent_initial_call=True,
)
def cb_load(_, path):
    try:
        df = pd.read_csv(path.strip())
        df.columns = ["DateTime", "ActivePower_kW", "WindSpeed_ms",
                      "TheoreticalPower_kWh", "WindDirection_deg"]
        df["DateTime"] = pd.to_datetime(df["DateTime"], format="%d %m %Y %H:%M")
        df = df.sort_values("DateTime").reset_index(drop=True)

        info = [{"Column": c,
                 "Dtype":    str(df[c].dtype),
                 "Non-Null": int(df[c].notna().sum()),
                 "Nulls":    int(df[c].isna().sum()),
                 "Min":  f"{df[c].min():.3f}"  if df[c].dtype != "object" else "—",
                 "Max":  f"{df[c].max():.3f}"  if df[c].dtype != "object" else "—",
                 "Mean": f"{df[c].mean():.3f}" if df[c].dtype != "object" else "—",
                 } for c in df.columns]
        cs = dict(backgroundColor=BG, color=TEXT, border="none")
        ch = dict(backgroundColor=BORDER, color=TEXT, fontWeight=700, border="none")

        content = html.Div([
            card(
                html.H6("Summary", style=dict(color=MUTED, marginBottom="12px")),
                html.Div([
                    kpi("Rows",  f"{len(df):,}"),
                    kpi("Cols",  str(df.shape[1])),
                    kpi("Start", df["DateTime"].min().strftime("%Y-%m-%d"), YELLOW),
                    kpi("End",   df["DateTime"].max().strftime("%Y-%m-%d"), YELLOW),
                    kpi("Nulls", str(int(df.isna().sum().sum())), GREEN),
                ], style=dict(display="flex", gap="12px", flexWrap="wrap")),
            ),
            card(
                html.H6("Column Info", style=dict(color=MUTED, marginBottom="10px")),
                dash_table.DataTable(
                    data=info,
                    columns=[{"name": k, "id": k} for k in info[0]],
                    style_table=dict(overflowX="auto"),
                    style_header=ch,
                    style_cell={**cs, "padding": "8px 12px", "border": f"1px solid {BORDER}"},
                    style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": CARD}],
                ),
            ),
            card(
                html.H6("First 10 Rows", style=dict(color=MUTED, marginBottom="10px")),
                dash_table.DataTable(
                    data=df.head(10).astype(str).to_dict("records"),
                    columns=[{"name": c, "id": c} for c in df.columns],
                    style_table=dict(overflowX="auto"),
                    style_header=ch,
                    style_cell={**cs, "padding": "8px 12px", "border": f"1px solid {BORDER}",
                                "maxWidth": "200px", "overflow": "hidden", "textOverflow": "ellipsis"},
                    style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": CARD}],
                ),
            ),
        ])
        return df.to_json(date_format="iso", orient="split"), \
               badge(f"✓ {len(df):,} rows loaded"), content
    except Exception as e:
        return None, badge(f"✗ {e}", RED), err_block(e)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 – EDA  (9 plots)
# ══════════════════════════════════════════════════════════════════════════════
def _lay_eda():
    return html.Div([
        card(
            html.H5("📊 Exploratory Data Analysis", style=dict(color=ACCENT, marginBottom="14px")),
            html.Div([run_btn("btn-eda", "▶  Run EDA"),
                      html.Span(id="eda-status")],
                     style=dict(display="flex", alignItems="center", gap="8px")),
        ),
        html.Div(id="eda-output"),
    ])

@app.callback(
    Output("eda-status", "children"),
    Output("eda-output", "children"),
    Input("btn-eda",     "n_clicks"),
    State("store-raw",   "data"),
    prevent_initial_call=True,
)
def cb_eda(_, raw):
    if not raw:
        return badge("⚠ Load data first", YELLOW), html.Div()
    try:
        df = pd.read_json(raw, orient="split")
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        df["Hour"]  = df["DateTime"].dt.hour
        df["Month"] = df["DateTime"].dt.month
        df["Date"]  = df["DateTime"].dt.date
        MONTHS = ["Jan","Feb","Mar","Apr","May","Jun",
                  "Jul","Aug","Sep","Oct","Nov","Dec"]

        # 1. Full time-series
        fig1 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             subplot_titles=["Active Power (kW)", "Wind Speed (m/s)"],
                             vertical_spacing=0.08)
        fig1.add_trace(go.Scatter(x=df["DateTime"], y=df["ActivePower_kW"],
                                   line=dict(color=ACCENT, width=0.8), name="Power"),
                       row=1, col=1)
        fig1.add_trace(go.Scatter(x=df["DateTime"], y=df["WindSpeed_ms"],
                                   line=dict(color=GREEN, width=0.8), name="Wind Speed"),
                       row=2, col=1)
        th(fig1, height=400, title_text="Full Time-Series Overview", showlegend=False)

        # 2. Power curve: actual vs theoretical
        samp = df.sample(min(4000, len(df)), random_state=42).sort_values("WindSpeed_ms")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=samp["WindSpeed_ms"], y=samp["ActivePower_kW"],
                                   mode="markers", marker=dict(color=ACCENT, size=3, opacity=0.5),
                                   name="Actual Power"))
        fig2.add_trace(go.Scatter(x=samp["WindSpeed_ms"], y=samp["TheoreticalPower_kWh"],
                                   mode="markers", marker=dict(color=YELLOW, size=3, opacity=0.4),
                                   name="Theoretical"))
        th(fig2, height=360, title="Power Curve – Actual vs Theoretical",
           xaxis_title="Wind Speed (m/s)", yaxis_title="Power (kW)")

        # 3. Correlation heatmap (using Heatmap, not px.imshow)
        num_cols = ["ActivePower_kW", "WindSpeed_ms", "TheoreticalPower_kWh", "WindDirection_deg"]
        corr = df[num_cols].corr().round(3)
        fig3 = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns.tolist(), y=corr.index.tolist(),
            colorscale="RdBu", zmid=0,
            text=corr.values.round(2), texttemplate="%{text}",
        ))
        th(fig3, height=340, title="Correlation Matrix")

        # 4. Distributions
        fig4 = make_subplots(rows=1, cols=2,
                              subplot_titles=["Active Power Distribution", "Wind Speed Distribution"])
        fig4.add_trace(go.Histogram(x=df["ActivePower_kW"], nbinsx=60,
                                     marker_color=ACCENT, opacity=0.85), row=1, col=1)
        fig4.add_trace(go.Histogram(x=df["WindSpeed_ms"],   nbinsx=60,
                                     marker_color=GREEN,   opacity=0.85), row=1, col=2)
        th(fig4, height=320, showlegend=False, title="Feature Distributions")

        # 5. Monthly averages
        monthly = df.groupby("Month").agg(
            AvgPower=("ActivePower_kW", "mean"),
            AvgWind=("WindSpeed_ms",    "mean"),
        ).reset_index()
        monthly["MonthName"] = monthly["Month"].apply(lambda x: MONTHS[x-1])
        fig5 = make_subplots(rows=1, cols=2,
                              subplot_titles=["Avg Active Power by Month", "Avg Wind Speed by Month"])
        fig5.add_trace(go.Bar(x=monthly["MonthName"], y=monthly["AvgPower"],
                               marker_color=ACCENT, name="Power"), row=1, col=1)
        fig5.add_trace(go.Bar(x=monthly["MonthName"], y=monthly["AvgWind"],
                               marker_color=GREEN,  name="Wind"),  row=1, col=2)
        th(fig5, height=320, showlegend=False, title="Monthly Averages")

        # 6. Hourly average power bar
        hourly = df.groupby("Hour")["ActivePower_kW"].mean().reset_index()
        fig6 = go.Figure(go.Bar(
            x=hourly["Hour"], y=hourly["ActivePower_kW"],
            marker=dict(color=hourly["ActivePower_kW"], colorscale="Blues", showscale=False),
        ))
        th(fig6, height=300, title="Average Active Power by Hour of Day",
           xaxis_title="Hour", yaxis_title="Avg Power (kW)")

        # 7. Daily energy output
        daily = df.groupby("Date")["ActivePower_kW"].sum().reset_index()
        daily.columns = ["Date", "TotalPower"]
        daily["Date"] = pd.to_datetime(daily["Date"])
        fig7 = go.Figure(go.Scatter(
            x=daily["Date"], y=daily["TotalPower"],
            fill="tozeroy", line=dict(color=ACCENT, width=1.5), name="Daily Energy",
        ))
        th(fig7, height=300, title="Daily Total Energy Output",
           xaxis_title="Date", yaxis_title="Sum Power (kW)")

        # 8. Wind direction vs power polar bar
        df["DirBin"] = (df["WindDirection_deg"] // 20 * 20).astype(int)
        polar = df.groupby("DirBin").agg(AvgPower=("ActivePower_kW", "mean")).reset_index()
        fig8 = go.Figure(go.Barpolar(
            r=polar["AvgPower"], theta=polar["DirBin"],
            marker=dict(color=polar["AvgPower"], colorscale="Blues", showscale=True,
                        colorbar=dict(title="Avg kW")),
        ))
        fig8.update_layout(**{**_BASE,
            "height": 380,
            "title": "Average Power by Wind Direction (20° bins)",
            "polar": dict(bgcolor=BG,
                          angularaxis=dict(color=TEXT, gridcolor=BORDER),
                          radialaxis=dict(color=TEXT,  gridcolor=BORDER)),
        })

        # 9. Power efficiency gap
        df["Gap"] = df["TheoreticalPower_kWh"] - df["ActivePower_kW"]
        fig9 = make_subplots(rows=1, cols=2,
                              subplot_titles=["Theoretical−Actual Gap Distribution",
                                              "Gap 7-day Rolling Mean"])
        fig9.add_trace(go.Histogram(x=df["Gap"], nbinsx=80,
                                     marker_color=RED, opacity=0.8), row=1, col=1)
        roll_gap = df.set_index("DateTime")["Gap"].resample("7D").mean().reset_index()
        fig9.add_trace(go.Scatter(x=roll_gap["DateTime"], y=roll_gap["Gap"],
                                   line=dict(color=YELLOW, width=1.5)), row=1, col=2)
        th(fig9, height=320, showlegend=False,
           title="Power Efficiency Gap  (Theoretical − Actual)")

        content = html.Div([
            card(graph(fig1)),
            html.Div([card(graph(fig2), style=dict(flex=1)),
                      card(graph(fig3), style=dict(flex=1))],
                     style=dict(display="flex", gap="16px")),
            card(graph(fig4)),
            card(graph(fig5)),
            html.Div([card(graph(fig6), style=dict(flex=1)),
                      card(graph(fig7), style=dict(flex=1))],
                     style=dict(display="flex", gap="16px")),
            html.Div([card(graph(fig8), style=dict(flex="0 0 400px")),
                      card(graph(fig9), style=dict(flex=1))],
                     style=dict(display="flex", gap="16px")),
        ])
        return badge("✓ 9 plots ready"), content
    except Exception as e:
        return badge(f"✗ {e}", RED), err_block(e)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 – FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
def _lay_feat():
    return html.Div([
        card(
            html.H5("🔧 Feature Engineering", style=dict(color=ACCENT, marginBottom="14px")),
            html.P("Lag features · rolling stats · cyclical time encoding · wind direction encoding",
                   style=dict(color=MUTED, fontSize="12px", marginBottom="12px")),
            html.Div([run_btn("btn-feat", "▶  Engineer Features"),
                      html.Span(id="feat-status")],
                     style=dict(display="flex", alignItems="center", gap="8px")),
        ),
        html.Div(id="feat-output"),
    ])

@app.callback(
    Output("store-features", "data"),
    Output("feat-status",    "children"),
    Output("feat-output",    "children"),
    Input("btn-feat",        "n_clicks"),
    State("store-raw",       "data"),
    prevent_initial_call=True,
)
def cb_feat(_, raw):
    if not raw:
        return None, badge("⚠ Load data first", YELLOW), html.Div()
    try:
        df = pd.read_json(raw, orient="split")
        df["DateTime"] = pd.to_datetime(df["DateTime"])

        df["Hour"]      = df["DateTime"].dt.hour
        df["DayOfWeek"] = df["DateTime"].dt.dayofweek
        df["Month"]     = df["DateTime"].dt.month
        df["DayOfYear"] = df["DateTime"].dt.dayofyear
        df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
        df["Hour_sin"]  = np.sin(2 * np.pi * df["Hour"]  / 24)
        df["Hour_cos"]  = np.cos(2 * np.pi * df["Hour"]  / 24)
        df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
        df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)
        df["WindDir_sin"] = np.sin(np.deg2rad(df["WindDirection_deg"]))
        df["WindDir_cos"] = np.cos(np.deg2rad(df["WindDirection_deg"]))

        for lag in [1, 6, 12, 24, 144]:
            df[f"Power_lag{lag}"]   = df["ActivePower_kW"].shift(lag)
            df[f"WindSpd_lag{lag}"] = df["WindSpeed_ms"].shift(lag)

        for w in [6, 12, 24, 144]:
            df[f"Power_rmean{w}"] = df["ActivePower_kW"].rolling(w).mean()
            df[f"Power_rstd{w}"]  = df["ActivePower_kW"].rolling(w).std()
            df[f"Wind_rmean{w}"]  = df["WindSpeed_ms"].rolling(w).mean()

        df = df.dropna().reset_index(drop=True)
        feat_cols = [c for c in df.columns if c != "DateTime"]
        target    = "ActivePower_kW"

        # Correlation bar
        corr = df[feat_cols].corr()[target].drop(target).abs()
        corr = corr.sort_values(ascending=False).head(20).reset_index()
        corr.columns = ["Feature", "AbsCorr"]
        fig_c = go.Figure(go.Bar(
            x=corr["AbsCorr"], y=corr["Feature"], orientation="h",
            marker=dict(color=corr["AbsCorr"], colorscale="Blues", showscale=False),
        ))
        th(fig_c, height=500, title="Top 20 Feature Correlations with Active Power",
           xaxis_title="|Pearson r|")
        fig_c.update_yaxes(autorange="reversed")

        # Rolling mean overlay
        n = min(2000, len(df))
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=df["DateTime"][:n], y=df["ActivePower_kW"][:n],
                                    line=dict(color=MUTED, width=0.8), opacity=0.6, name="Raw"))
        fig_r.add_trace(go.Scatter(x=df["DateTime"][:n], y=df["Power_rmean6"][:n],
                                    line=dict(color=ACCENT, width=2), name="1-hr MA"))
        fig_r.add_trace(go.Scatter(x=df["DateTime"][:n], y=df["Power_rmean144"][:n],
                                    line=dict(color=GREEN, width=2), name="24-hr MA"))
        th(fig_r, height=300, title="Rolling Means — Active Power (first 2 000 pts)",
           xaxis_title="Time", yaxis_title="Power (kW)")

        content = html.Div([
            card(
                html.H6("Engineered Feature Summary", style=dict(color=MUTED, marginBottom="12px")),
                html.Div([
                    kpi("Total Features",  str(len(feat_cols))),
                    kpi("Rows (after dropna)", f"{len(df):,}"),
                    kpi("Lag Features",    str(len([c for c in feat_cols if "lag" in c]))),
                    kpi("Rolling Stats",   str(len([c for c in feat_cols if "rmean" in c or "rstd" in c]))),
                ], style=dict(display="flex", gap="12px", flexWrap="wrap")),
            ),
            card(graph(fig_r)),
            card(graph(fig_c)),
        ])
        return df.to_json(date_format="iso", orient="split"), \
               badge(f"✓ {len(feat_cols)} features · {len(df):,} rows"), content
    except Exception as e:
        return None, badge(f"✗ {e}", RED), err_block(e)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 – ML BASELINE
# ══════════════════════════════════════════════════════════════════════════════
def _lay_ml():
    return html.Div([
        card(
            html.H5("🤖 ML Baseline Models", style=dict(color=ACCENT, marginBottom="14px")),
            html.P("Linear Regression  ·  Random Forest  (80/20 chronological split)",
                   style=dict(color=MUTED, fontSize="12px", marginBottom="12px")),
            html.Div([run_btn("btn-ml", "▶  Train ML Models"),
                      html.Span(id="ml-status")],
                     style=dict(display="flex", alignItems="center", gap="8px")),
        ),
        dcc.Loading(type="circle", color=ACCENT, children=html.Div(id="ml-output")),
    ])

@app.callback(
    Output("store-ml",  "data"),
    Output("ml-status", "children"),
    Output("ml-output", "children"),
    Input("btn-ml",     "n_clicks"),
    State("store-features", "data"),
    prevent_initial_call=True,
)
def cb_ml(_, feat_data):
    if not feat_data:
        return None, badge("⚠ Run Feature Engineering first", YELLOW), html.Div()
    try:
        df = pd.read_json(feat_data, orient="split")
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        drop = ["DateTime", "ActivePower_kW",
                "Hour", "DayOfWeek", "Month", "DayOfYear", "IsWeekend"]
        feat_cols = [c for c in df.columns if c not in drop]
        X = df[feat_cols].values
        y = df["ActivePower_kW"].values
        split = int(len(X) * 0.8)
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]
        dates_te = df["DateTime"].iloc[split:].reset_index(drop=True)

        res = {}
        rf_model = None
        for name, mdl in [("Linear Regression", LinearRegression()),
                           ("Random Forest", RandomForestRegressor(
                               n_estimators=100, n_jobs=-1, random_state=42))]:
            mdl.fit(X_tr, y_tr)
            p = mdl.predict(X_te)
            res[name] = dict(
                mae=float(mean_absolute_error(y_te, p)),
                mse=float(mean_squared_error(y_te, p)),
                rmse=float(np.sqrt(mean_squared_error(y_te, p))),
                r2=float(r2_score(y_te, p)),
                pred=p.tolist(),
            )
            if name == "Random Forest":
                rf_model = mdl

        res["_y_test"] = y_te.tolist()
        res["_dates"]  = dates_te.astype(str).tolist()

        # Feature importance
        imp = pd.Series(rf_model.feature_importances_, index=feat_cols) \
                .sort_values(ascending=False).head(15).reset_index()
        imp.columns = ["Feature", "Importance"]
        fig_fi = go.Figure(go.Bar(
            x=imp["Importance"], y=imp["Feature"], orientation="h",
            marker=dict(color=imp["Importance"], colorscale="Blues", showscale=False),
        ))
        th(fig_fi, height=440, title="Random Forest — Top 15 Feature Importances",
           xaxis_title="Importance")
        fig_fi.update_yaxes(autorange="reversed")

        # Predictions overlay
        n = min(1000, len(y_te))
        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=dates_te[:n], y=y_te[:n],
                                       line=dict(color=MUTED, width=1), name="Actual"))
        fig_pred.add_trace(go.Scatter(x=dates_te[:n], y=res["Linear Regression"]["pred"][:n],
                                       line=dict(color=YELLOW, width=1.5, dash="dash"),
                                       name="Linear Reg."))
        fig_pred.add_trace(go.Scatter(x=dates_te[:n], y=res["Random Forest"]["pred"][:n],
                                       line=dict(color=GREEN, width=1.5),
                                       name="Random Forest"))
        th(fig_pred, height=340,
           title="Predictions vs Actual (first 1 000 test samples)",
           xaxis_title="Time", yaxis_title="Power (kW)")

        def _mc(name, r):
            col = GREEN if r["r2"] > 0.9 else YELLOW
            return card(
                html.H6(name, style=dict(color=ACCENT, marginBottom="10px")),
                html.Div([kpi("R²",   f"{r['r2']:.4f}", col),
                          kpi("MAE",  f"{r['mae']:.1f}"),
                          kpi("RMSE", f"{r['rmse']:.1f}")],
                         style=dict(display="flex", gap="10px")),
                style=dict(flex=1),
            )

        content = html.Div([
            html.Div([_mc("Linear Regression", res["Linear Regression"]),
                      _mc("Random Forest",     res["Random Forest"])],
                     style=dict(display="flex", gap="16px", flexWrap="wrap")),
            card(graph(fig_pred)),
            card(graph(fig_fi)),
        ])
        return json.dumps(res), badge("✓ Models trained"), content
    except Exception as e:
        return None, badge(f"✗ {e}", RED), err_block(e)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 – RNN / LSTM
# ══════════════════════════════════════════════════════════════════════════════
def _lay_rnn():
    def _inp(bid, val, w):
        return dbc.Input(id=bid, value=val, type="number",
                         style=dict(background=BG, color=TEXT, border=f"1px solid {BORDER}",
                                    borderRadius="6px", width=w))
    return html.Div([
        card(
            html.H5("🧠 RNN / LSTM Forecasting", style=dict(color=ACCENT, marginBottom="14px")),
            html.Div([
                html.Div([html.Label("Look-back",  style=dict(color=MUTED, fontSize="11px")),
                          _inp("rnn-lb", "24", "80px")], style=dict(marginRight="16px")),
                html.Div([html.Label("Epochs",     style=dict(color=MUTED, fontSize="11px")),
                          _inp("rnn-ep", "20", "70px")], style=dict(marginRight="16px")),
                html.Div([html.Label("Batch Size", style=dict(color=MUTED, fontSize="11px")),
                          _inp("rnn-bs", "64", "70px")], style=dict(marginRight="20px")),
                run_btn("btn-rnn", "▶  Train LSTM"),
                html.Span(id="rnn-status"),
            ], style=dict(display="flex", alignItems="flex-end", gap="8px", flexWrap="wrap")),
        ),
        dcc.Loading(type="circle", color=ACCENT, children=html.Div(id="rnn-output")),
    ])

@app.callback(
    Output("store-rnn",  "data"),
    Output("rnn-status", "children"),
    Output("rnn-output", "children"),
    Input("btn-rnn",     "n_clicks"),
    State("store-raw",   "data"),
    State("rnn-lb",      "value"),
    State("rnn-ep",      "value"),
    State("rnn-bs",      "value"),
    prevent_initial_call=True,
)
def cb_rnn(_, raw, lb, ep, bs):
    if not raw:
        return None, badge("⚠ Load data first", YELLOW), html.Div()
    try:
        lb, ep, bs = int(lb or 24), int(ep or 20), int(bs or 64)
        df = pd.read_json(raw, orient="split")
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        df = df.sort_values("DateTime").reset_index(drop=True)

        feats  = ["ActivePower_kW", "WindSpeed_ms",
                  "TheoreticalPower_kWh", "WindDirection_deg"]
        target = "ActivePower_kW"
        sx = MinMaxScaler(); sy = MinMaxScaler()
        Xs = sx.fit_transform(df[feats])
        ys = sy.fit_transform(df[[target]])

        seqX, seqy = [], []
        for i in range(lb, len(Xs)):
            seqX.append(Xs[i-lb:i]); seqy.append(ys[i, 0])
        seqX = np.array(seqX); seqy = np.array(seqy)

        split = int(len(seqX) * 0.8)
        X_tr, X_te = seqX[:split], seqX[split:]
        y_tr, y_te = seqy[:split], seqy[split:]
        dates_te = df["DateTime"].iloc[split + lb:].reset_index(drop=True)

        tf.random.set_seed(42)
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(lb, len(feats))),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        hist = model.fit(X_tr, y_tr, validation_split=0.1, epochs=ep, batch_size=bs,
                         callbacks=[EarlyStopping(patience=5, restore_best_weights=True, verbose=0)],
                         verbose=0)

        pred_s = model.predict(X_te, verbose=0).flatten()
        pred   = sy.inverse_transform(pred_s.reshape(-1,1)).flatten()
        actual = sy.inverse_transform(y_te.reshape(-1,1)).flatten()

        res = dict(
            mae=float(mean_absolute_error(actual, pred)),
            mse=float(mean_squared_error(actual, pred)),
            rmse=float(np.sqrt(mean_squared_error(actual, pred))),
            r2=float(r2_score(actual, pred)),
            pred=pred.tolist(), actual=actual.tolist(),
            dates=dates_te.astype(str).tolist(),
            train_loss=hist.history["loss"],
            val_loss=hist.history.get("val_loss", []),
            epochs_ran=len(hist.history["loss"]),
        )

        fig_l = go.Figure()
        fig_l.add_trace(go.Scatter(y=res["train_loss"],
                                    line=dict(color=ACCENT, width=2), name="Train Loss"))
        if res["val_loss"]:
            fig_l.add_trace(go.Scatter(y=res["val_loss"],
                                        line=dict(color=YELLOW, width=2, dash="dash"), name="Val Loss"))
        th(fig_l, height=280, title=f"Training Loss  ·  {res['epochs_ran']} epochs",
           xaxis_title="Epoch", yaxis_title="MSE")

        n = min(1000, len(actual))
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=list(range(n)), y=actual[:n],
                                    line=dict(color=MUTED, width=1), name="Actual"))
        fig_p.add_trace(go.Scatter(x=list(range(n)), y=pred[:n],
                                    line=dict(color=ACCENT, width=1.5), name="LSTM"))
        th(fig_p, height=340, title=f"LSTM Predictions vs Actual (first {n} samples)",
           xaxis_title="Sample", yaxis_title="Power (kW)")

        n2 = min(3000, len(actual))
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=actual[:n2], y=pred[:n2], mode="markers",
                                    marker=dict(color=ACCENT, size=3, opacity=0.4), name="Predictions"))
        mn, mx = float(actual.min()), float(actual.max())
        fig_s.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx],
                                    line=dict(color=RED, dash="dash", width=2), name="Perfect fit"))
        th(fig_s, height=340, title="Actual vs Predicted Scatter",
           xaxis_title="Actual (kW)", yaxis_title="Predicted (kW)")

        col = GREEN if res["r2"] > 0.9 else YELLOW
        content = html.Div([
            card(
                html.H6("LSTM Metrics", style=dict(color=MUTED, marginBottom="10px")),
                html.Div([
                    kpi("R²",        f"{res['r2']:.4f}", col),
                    kpi("MAE",       f"{res['mae']:.1f}"),
                    kpi("RMSE",      f"{res['rmse']:.1f}"),
                    kpi("Epochs",    str(res["epochs_ran"])),
                    kpi("Look-back", f"{lb} steps"),
                ], style=dict(display="flex", gap="12px", flexWrap="wrap")),
            ),
            card(graph(fig_l)),
            html.Div([card(graph(fig_p), style=dict(flex=1)),
                      card(graph(fig_s), style=dict(flex=1))],
                     style=dict(display="flex", gap="16px")),
        ])
        return json.dumps(res), badge(f"✓ R² = {res['r2']:.4f}"), content
    except Exception as e:
        return None, badge(f"✗ {e}", RED), err_block(e)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 – EVALUATION
# ══════════════════════════════════════════════════════════════════════════════
def _lay_eval():
    return html.Div([
        card(
            html.H5("📈 Model Evaluation & Comparison",
                    style=dict(color=ACCENT, marginBottom="14px")),
            html.Div([run_btn("btn-eval", "▶  Compare All Models"),
                      html.Span(id="eval-status")],
                     style=dict(display="flex", alignItems="center", gap="8px")),
        ),
        html.Div(id="eval-output"),
    ])

@app.callback(
    Output("eval-status", "children"),
    Output("eval-output", "children"),
    Input("btn-eval",     "n_clicks"),
    State("store-ml",     "data"),
    State("store-rnn",    "data"),
    prevent_initial_call=True,
)
def cb_eval(_, ml_data, rnn_data):
    if not ml_data and not rnn_data:
        return badge("⚠ Train at least one model first", YELLOW), html.Div()
    try:
        rows = []
        if ml_data:
            ml = json.loads(ml_data)
            for nm in ["Linear Regression", "Random Forest"]:
                r = ml[nm]
                rows.append(dict(Model=nm, R2=round(r["r2"],4),
                                  MAE=round(r["mae"],1), RMSE=round(r["rmse"],1)))
        if rnn_data:
            rnn = json.loads(rnn_data)
            rows.append(dict(Model="LSTM", R2=round(rnn["r2"],4),
                              MAE=round(rnn["mae"],1), RMSE=round(rnn["rmse"],1)))

        mdf = pd.DataFrame(rows)
        cmap = {"Linear Regression": YELLOW, "Random Forest": GREEN, "LSTM": ACCENT}

        fig_b = make_subplots(rows=1, cols=3,
                               subplot_titles=["R² ↑", "MAE ↓", "RMSE ↓"])
        for _, row in mdf.iterrows():
            c = cmap.get(row["Model"], ACCENT)
            fig_b.add_trace(go.Bar(x=[row["Model"]], y=[row["R2"]],
                                    marker_color=c, showlegend=False), 1, 1)
            fig_b.add_trace(go.Bar(x=[row["Model"]], y=[row["MAE"]],
                                    marker_color=c, showlegend=False), 1, 2)
            fig_b.add_trace(go.Bar(x=[row["Model"]], y=[row["RMSE"]],
                                    marker_color=c, showlegend=False), 1, 3)
        th(fig_b, height=320, title="Model Comparison")

        overlay = None
        if ml_data and rnn_data:
            ml = json.loads(ml_data); rnn = json.loads(rnn_data)
            n = min(500, len(rnn["actual"]))
            overlay = go.Figure()
            overlay.add_trace(go.Scatter(y=rnn["actual"][:n],
                                          line=dict(color=MUTED, width=1), name="Actual"))
            overlay.add_trace(go.Scatter(y=ml["Random Forest"]["pred"][-n:],
                                          line=dict(color=GREEN, width=1.5, dash="dash"),
                                          name="Random Forest"))
            overlay.add_trace(go.Scatter(y=rnn["pred"][:n],
                                          line=dict(color=ACCENT, width=1.5), name="LSTM"))
            th(overlay, height=340, title="All Models — Overlay (500 test samples)",
               xaxis_title="Sample", yaxis_title="Power (kW)")

        cs = dict(backgroundColor=BG, color=TEXT, border="none")
        ch = dict(backgroundColor=BORDER, color=TEXT, fontWeight=700, border="none")
        content = html.Div([
            card(
                html.H6("Metrics Summary", style=dict(color=MUTED, marginBottom="12px")),
                dash_table.DataTable(
                    data=mdf.to_dict("records"),
                    columns=[{"name": c, "id": c} for c in mdf.columns],
                    style_table=dict(overflowX="auto"),
                    style_header=ch,
                    style_cell={**cs, "padding": "10px 16px", "textAlign": "center",
                                "border": f"1px solid {BORDER}", "fontSize": "14px"},
                    style_data_conditional=[
                        {"if": {"column_id": "R2", "filter_query": "{R2} > 0.9"},
                         "color": GREEN, "fontWeight": 700},
                        {"if": {"row_index": "odd"}, "backgroundColor": CARD},
                    ],
                ),
            ),
            card(graph(fig_b)),
            *([ card(graph(overlay)) ] if overlay else []),
        ])
        return badge("✓ Comparison ready"), content
    except Exception as e:
        return badge(f"✗ {e}", RED), err_block(e)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
