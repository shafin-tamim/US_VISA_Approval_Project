from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from uvicorn import run

from us_visa.pipline.prediction_pipeline import (
    PredictionPipeline,
    USvisaData,
)

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

pipeline = PredictionPipeline()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": None
        }
    )


@app.post("/", response_class=HTMLResponse)
async def predict(request: Request):

    form = await request.form()

    input_data = USvisaData(
        continent=form.get("continent"),
        education_of_employee=form.get("education_of_employee"),
        has_job_experience=form.get("has_job_experience"),
        requires_job_training=form.get("requires_job_training"),
        no_of_employees=int(form.get("no_of_employees")),
        region_of_employment=form.get("region_of_employment"),
        prevailing_wage=float(form.get("prevailing_wage")),
        unit_of_wage=form.get("unit_of_wage"),
        full_time_position=form.get("full_time_position"),
        company_age=int(form.get("company_age")),
    )

    df = input_data.get_data_as_dataframe()

    print(df)
    print(df.dtypes)

    prediction = pipeline.predict(df)

    result = (
        "Visa Approved ✅"
        if prediction[0] == 1
        else "Visa Denied ❌"
    )

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": result,
        },
    )


if __name__ == "__main__":
    run(app, host="0.0.0.0", port=8080)