from us_visa.pipline.prediction_pipeline import PredictionPipeline, USvisaData

input_data = USvisaData(
    continent="Africa",
    education_of_employee="Master's",
    has_job_experience="Y",
    requires_job_training="Y",
    no_of_employees=120,
    region_of_employment="West",
    prevailing_wage=85000.0,
    unit_of_wage="Year",
    full_time_position="Y",
    company_age=23,
)

df = input_data.get_data_as_dataframe()

print(df)

pipeline = PredictionPipeline()

prediction = pipeline.predict(df)

print("Prediction:", prediction)

if prediction[0] == 1:
    print("Visa Status: Certified")
else:
    print("Visa Status: Denied")