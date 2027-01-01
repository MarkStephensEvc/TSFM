import io, os
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from config import TEAL, GREEN, BAND, NAVY, GREY, LIGHT, GRID, FONT


if os.environ.get("BLOB_ACCOUNT_URL"):                       # in Azure: read from Blob Storage
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient
    # The user-assigned managed identity in Azure (AZURE_CLIENT_ID picks it); your az login locally
    credential = DefaultAzureCredential(managed_identity_client_id=os.environ.get("AZURE_CLIENT_ID"))
    _service = BlobServiceClient(os.environ["BLOB_ACCOUNT_URL"], credential=credential)
    _container = _service.get_container_client(os.environ["BLOB_CONTAINER"])
    _prefix = os.environ.get("BLOB_PREFIX", "").strip("/")       # the same folder the pipeline writes to
    
    def read_csv(path, **kw):
        blob = f"{_prefix}/{path}" if _prefix else path
        return pd.read_csv(io.BytesIO(_container.download_blob(blob).readall()), **kw)
else:                                                         # locally: read files from ./sample
    def read_csv(path, **kw):
        return pd.read_csv(os.path.join("sample", os.path.basename(path)), **kw)


def make_chart(hist, fc, years=3):
    """Actual sales and the forecast in the EVC chart style: a bold teal line, direct labels
    instead of a legend, a green dot on the latest month and a callout on the forecast."""
    h = hist[hist["timestamp"] > hist["timestamp"].max() - pd.DateOffset(years=years)]
    day = lambda t: f"{t:%Y-%m-%d}"                           # dates as text: the chart widget mis-sends datetimes
    hx, fx = h["timestamp"].dt.strftime("%Y-%m-%d"), fc["timestamp"].dt.strftime("%Y-%m-%d")
    last_t, last_y = h["timestamp"].iloc[-1], h["ev"].iloc[-1]
    end = fc.iloc[-1]
    lines = pd.concat([
        pd.DataFrame({"month": hx.values, "sales": h["ev"].values, "series": "Actual"}),
        pd.DataFrame({"month": [day(last_t), *fx], "sales": [last_y, *fc["q50"]],   # joined at the last actual
                      "series": "Forecast"}),
    ], ignore_index=True)
    fig = px.line(lines, x="month", y="sales", color="series", line_dash="series",
                  color_discrete_map={"Actual": TEAL, "Forecast": TEAL},
                  line_dash_map={"Actual": "solid", "Forecast": "dash"})
    fig.update_traces(selector=dict(name="Actual"), line_width=4, mode="lines+markers",
                      marker=dict(size=7, color="white", line=dict(color=TEAL, width=2)),
                      hovertemplate="Actual %{y:,.0f}<extra></extra>")
    fig.update_traces(selector=dict(name="Forecast"), line_width=3,
                      hovertemplate="Forecast %{y:,.0f}<extra></extra>")
    fig.add_traces([
        go.Scatter(x=fx, y=fc["q90"], mode="lines", line_width=0,     # the band: upper edge,
                   showlegend=False, hoverinfo="skip"),
        go.Scatter(x=fx, y=fc["q10"], mode="lines", line_width=0,     # then lower edge filled up to it
                   fill="tonexty", fillcolor=BAND, showlegend=False, customdata=fc["q90"],
                   hovertemplate="80% range %{y:,.0f} to %{customdata:,.0f}<extra></extra>"),
        go.Scatter(x=[day(last_t)], y=[last_y], mode="markers", showlegend=False, hoverinfo="skip",
                   marker=dict(size=18, color=GREEN, line=dict(color="white", width=2))),
    ])

    fig.add_annotation(x=day(last_t), y=last_y, text=f"<b>{last_t:%b %Y}  {last_y:,.0f}</b>",     # the latest actual
                       showarrow=False, xanchor="right", yanchor="bottom", xshift=-10, yshift=10,
                       font=dict(color=NAVY, size=14))
    fig.add_annotation(x=day(end["timestamp"]), y=end["q50"], showarrow=False, xanchor="left", xshift=12,
                       text=f"<b>Forecast  {end['q50']:,.0f}</b>", font=dict(color=TEAL, size=17))
    fig.add_annotation(x=day(end["timestamp"]), y=end["q50"], showarrow=False, xanchor="left", xshift=12,
                       yshift=-22, font=dict(color=GREY, size=13),
                       text=f"80% range {end['q10']:,.0f} to {end['q90']:,.0f}")
    mid = fc.iloc[len(fc) // 2]                                       # the callout points at the band's middle
    fig.add_annotation(x=day(mid["timestamp"]), y=mid["q90"], ax=-150, ay=-70, showarrow=True,
                       text="<b>Forecast for the<br>next six months</b>", align="center",
                       font=dict(color=NAVY, size=15), bgcolor="#F0FAFD", bordercolor=TEAL,
                       borderwidth=2, borderpad=10, arrowcolor=TEAL, arrowwidth=1.5, arrowhead=2)

    fig.update_layout(
        template="plotly_white", height=480, showlegend=False, dragmode=False,
        margin=dict(l=10, r=200, t=20, b=10), hovermode="x unified",
        font=dict(family=FONT, color=GREY, size=13),
        hoverlabel=dict(font=dict(family=FONT, color=NAVY), bgcolor="white", bordercolor=LIGHT),
        xaxis=dict(type="date", title=None, showgrid=False, showline=True, linecolor=LIGHT, ticks="",
                   range=[day(h["timestamp"].iloc[0] - pd.Timedelta(days=20)),       # fixed, so the labels
                          day(end["timestamp"] + pd.Timedelta(days=20))],             # don't stretch it
                   dtick="M3" if years <= 2 else "M6", tickformat="%b<br>%Y", hoverformat="%B %Y"),
        yaxis=dict(title=None, tickformat=",", rangemode="tozero", gridcolor=GRID, zeroline=False,
                   showline=False, ticks=""),
    )
    return fig


def accuracy(perf, months=12):
    """The accuracy measures for the public page, from the last `months` months scored (Part 15's performance.csv)."""
    if perf.empty:
        return None
    p = perf.drop_duplicates(["timestamp", "h"], keep="last")           # a month is scored once per horizon
    p = p[p["timestamp"] > p["timestamp"].max() - pd.DateOffset(months=months)]
    p = p.assign(err=(p["q50"] - p["y"]) / p["y"] * 100)                # % gap: positive = forecast too high
    one = p[p["h"] == 1].sort_values("timestamp")                       # the forecast made one month before
    if one.empty:
        return None
    return {
        "one": one,
        "months": len(one),
        "inside": int(one["inside"].astype(bool).sum()),
        "mape": one["err"].abs().mean(),
        "bias": one["err"].mean(),
        "skill": 100 * (1 - one["ql"].sum() / one["ql_snaive"].sum()) if one["ql_snaive"].notna().all() else None,
        "by_h": p.groupby("h")["err"].apply(lambda e: e.abs().mean()),
    }

def make_past_chart(hist, one):
    """Each month's actual sales against the forecast made a month before, with its 80% range."""
    day = lambda t: f"{t:%Y-%m-%d}"
    a = hist[(hist["timestamp"] >= one["timestamp"].min()) & (hist["timestamp"] <= one["timestamp"].max())]
    fig = px.line(x=a["timestamp"].map(day), y=a["ev"], color_discrete_sequence=[TEAL])
    fig.update_traces(line_width=4, mode="lines+markers", name="Actual", showlegend=True,
                      marker=dict(size=7, color="white", line=dict(color=TEAL, width=2)),
                      hovertemplate="Actual %{y:,.0f}<extra></extra>")
    fig.add_trace(go.Scatter(
        x=one["timestamp"].map(day), y=one["q50"], mode="markers", name="Forecast a month before",
        marker=dict(size=10, color=NAVY, symbol="diamond"),
        error_y=dict(type="data", symmetric=False, array=one["q90"] - one["q50"],
                     arrayminus=one["q50"] - one["q10"], color=LIGHT, thickness=2, width=6),
        customdata=one[["q10", "q90"]], hovertemplate="Forecast %{y:,.0f} (range %{customdata[0]:,.0f} "
                                                      "to %{customdata[1]:,.0f})<extra></extra>"))
    fig.update_layout(
        template="plotly_white", height=380, dragmode=False, hovermode="x unified",
        margin=dict(l=10, r=10, t=10, b=10), font=dict(family=FONT, color=GREY, size=13),
        legend=dict(title=None, orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(color=NAVY)),
        hoverlabel=dict(font=dict(family=FONT, color=NAVY), bgcolor="white", bordercolor=LIGHT),
        xaxis=dict(type="date", title=None, showgrid=False, showline=True, linecolor=LIGHT,
                   tickformat="%b<br>%Y", dtick="M2", hoverformat="%B %Y"),
        yaxis=dict(title=None, tickformat=",", rangemode="tozero", gridcolor=GRID, zeroline=False),
    )
    return fig