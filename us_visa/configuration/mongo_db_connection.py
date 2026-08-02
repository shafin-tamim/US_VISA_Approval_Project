import os
import sys
import certifi
import dotenv
import pymongo

from us_visa.constants import DATABASE_NAME
from us_visa.exception import USvisaException
from us_visa.logger import logging

dotenv.load_dotenv()
ca = certifi.where()


class MongoDBClient:
    client = None

    def __init__(self, database_name=DATABASE_NAME):
        try:
            if MongoDBClient.client is None:
                mongo_uri = os.getenv("MONGODB_URL")

                if not mongo_uri:
                    raise ValueError("MONGODB_URL not found in .env")

                MongoDBClient.client = pymongo.MongoClient(
                    mongo_uri,
                    tlsCAFile=ca
                )

                logging.info("MongoDB connection established successfully.")

            self.client = MongoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name

        except Exception as e:
            raise USvisaException(e, sys)