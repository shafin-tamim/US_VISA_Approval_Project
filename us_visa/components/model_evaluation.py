import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import f1_score

from us_visa.constants import TARGET_COLUMN, CURRENT_YEAR
from us_visa.entity.artifact_entity import (
    DataIngestionArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from us_visa.entity.config_entity import ModelEvaluationConfig
from us_visa.entity.estimator import TargetValueMapping
from us_visa.exception import USvisaException
from us_visa.logger import logging
from us_visa.utils.main_utils import load_object


@dataclass
class EvaluateModelResponse:
    trained_model_f1_score: float
    is_model_accepted: bool
    difference: float


class ModelEvaluation:

    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ):
        try:
            self.model_eval_config = model_eval_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.model_trainer_artifact = model_trainer_artifact

        except Exception as e:
            raise USvisaException(e, sys) from e

    def get_trained_model(self):
        try:
            return load_object(
                self.model_trainer_artifact.trained_model_file_path
            )
        except Exception as e:
            raise USvisaException(e, sys) from e

    def evaluate_model(self) -> EvaluateModelResponse:
        try:

            test_df = pd.read_csv(
                self.data_ingestion_artifact.test_file_path
            )

            test_df["company_age"] = (
                CURRENT_YEAR - test_df["yr_of_estab"]
            )

            X = test_df.drop(columns=[TARGET_COLUMN])
            y = test_df[TARGET_COLUMN].replace(
                TargetValueMapping()._asdict()
            )

            model = self.get_trained_model()

            y_pred = model.predict(X)

            trained_model_f1 = f1_score(y, y_pred)

            logging.info(
                f"Model F1 Score: {trained_model_f1:.4f}"
            )

            return EvaluateModelResponse(
                trained_model_f1_score=trained_model_f1,
                is_model_accepted=True,
                difference=trained_model_f1,
            )

        except Exception as e:
            raise USvisaException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:

            evaluation = self.evaluate_model()

            artifact = ModelEvaluationArtifact(
                is_model_accepted=evaluation.is_model_accepted,
                changed_accuracy=evaluation.difference,
                metric_artifact=self.model_trainer_artifact.metric_artifact,
            )

            logging.info(
                f"Model Evaluation Artifact: {artifact}"
            )

            return artifact

        except Exception as e:
            raise USvisaException(e, sys) from e