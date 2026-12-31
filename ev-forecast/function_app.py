import azure.functions as func
import datetime
import json
import logging
import pipeline.run import run_monthly

app = func.FunctionApp()

@app.timer_trigger(schedule = "0 0 0 10 * *", arg_name = "timer",
                   run_in_startup = False, use_monitor = True )

def monthly_forecast(timer: func.TimerRequest) -> None:
    if timer.past_due:
        logging.warning("Timer is past due; running now.")
    summary = run_monthly() 
    logging.info("Monthly run finished: %s", summary)