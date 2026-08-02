import os
import glob
import sys
import pandas as pd

from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import load_object


class USvisaData:
    """
    Converts user input into a Pandas DataFrame.
    """

    def __init__(
        self,
        continent: str,
        education_of_employee: str,
        has_job_experience: str,
        requires_job_training: str,
        no_of_employees: int,
        region_of_employment: str,
        prevailing_wage: float,
        unit_of_wage: str,
        full_time_position: str,
        company_age: int,
    ):
        self.continent = continent
        self.education_of_employee = education_of_employee
        self.has_job_experience = has_job_experience
        self.requires_job_training = requires_job_training
        self.no_of_employees = no_of_employees
        self.region_of_employment = region_of_employment
        self.prevailing_wage = prevailing_wage
        self.unit_of_wage = unit_of_wage
        self.full_time_position = full_time_position
        self.company_age = company_age

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            data = {
                "continent": [self.continent],
                "education_of_employee": [self.education_of_employee],
                "has_job_experience": [self.has_job_experience],
                "requires_job_training": [self.requires_job_training],
                "no_of_employees": [self.no_of_employees],
                "region_of_employment": [self.region_of_employment],
                "prevailing_wage": [self.prevailing_wage],
                "unit_of_wage": [self.unit_of_wage],
                "full_time_position": [self.full_time_position],
                "company_age": [self.company_age],
            }

            return pd.DataFrame(data)

        except Exception as e:
            raise USvisaException(e, sys) from e


class PredictionPipeline:
    """
    Loads the latest trained model and performs prediction.
    """

    def __init__(self):
        try:
            model_paths = glob.glob(
                os.path.join(
                    "artifact",
                    "*",
                    "model_trainer",
                    "trained_model",
                    "model.pkl",
                )
            )

            if not model_paths:
                raise FileNotFoundError("No trained model found.")

            latest_model = max(model_paths, key=os.path.getctime)

            logging.info(f"Loading model from: {latest_model}")

            self.model = load_object(latest_model)

        except Exception as e:
            raise USvisaException(e, sys) from e

    def predict(self, features: pd.DataFrame):
        try:
            prediction = self.model.predict(features)
            return prediction

        except Exception as e:
            raise USvisaException(e, sys) from e