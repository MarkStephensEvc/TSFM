import io, os
from pathlib import Path
import pandas as pd

from shiny import App, reactive, render, req, ui
from shinywidgets import output_widget, render_plotly
import plotly.express as px

from utils import read_csv, make_chart, accuracy, make_past_chart
from config import TEAL, GREEN, BAND, NAVY




app_ui = ui.page_fluid(
    ui.head_content(                                              # the site's typeface
        ui.tags.link(rel="preconnect", href="https://fonts.googleapis.com"),
        ui.tags.link(rel="stylesheet",
                     href="https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700&display=swap"),
    ),
    ui.include_css(Path(__file__).parent / "styles.css"),
    ui.p("EV sales forecast", class_="evc-kicker"),
    ui.h2(ui.output_text("headline", inline=True), class_="evc-title"),
    ui.navset_underline(
        ui.nav_panel(
            "Forecast",
            ui.p(ui.output_text("subtitle", inline=True), class_="evc-subtitle"),
            ui.div(output_widget("chart"), class_="evc-chart"),
        ),
        ui.nav_panel(
            "Accuracy",
            ui.p("How close past forecasts came to the sales that followed, over the last 12 months. "
                 "Each month is checked against the forecast published a month before.", class_="evc-subtitle"),
            ui.output_ui("tiles"),
            ui.output_ui("past_title"),
            output_widget("past_chart"),
            ui.output_ui("horizon_title"),
            output_widget("horizon_chart"),
        ),
        id="tabs",
    ),
    ui.p("Source: monthly new vehicle sales, Electric Vehicle Council and FCAI VFACTS. "   # TODO: your wording
         "New EVs are battery electric vehicles. The forecast is updated monthly.", class_="evc-source"),
    title="EV sales forecast",
)
    

def server(input, output, session):
    @reactive.calc
    def data():
        reactive.invalidate_later(3600*24)                       # re-read hourly; new data lands monthly
        hist = read_csv("data/monthly_sales.csv", parse_dates=["timestamp"])
        fc = read_csv("forecasts/latest.csv", parse_dates=["timestamp", "origin"])
        return hist, fc

    @render.text
    def headline():
        _, fc = data()
        end = fc.iloc[-1]
        return f"New EV sales forecast at about {end['q50']:,.0f} a month by {end['timestamp']:%B %Y}"

    @render.text
    def subtitle():
        hist, _ = data()
        return (f"New battery electric vehicles sold each month, to {hist['timestamp'].max():%B %Y}, and the "
                f"forecast for the next six months. The shaded band is the 80% range: the forecast expects "
                f"sales to fall inside it four months in five.")
    
    @render_plotly
    def chart():
        hist, fc = data()
        return make_chart(hist, fc)
    
    @reactive.calc
    def acc():
        reactive.invalidate_later(3600)
        try:
            perf = read_csv("logs/performance.csv", parse_dates=["timestamp", "origin"])
        except Exception:                                     # not there until the first month is scored
            perf = pd.DataFrame()
        return accuracy(perf)
    
    @render_plotly
    def past_chart():
        a = acc()
        req(a)
        hist, _ = data()
        return make_past_chart(hist, a["one"])


app = App(app_ui, server)