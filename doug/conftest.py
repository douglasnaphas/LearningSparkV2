import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark():
    """One local SparkSession shared by every test, since starting one is slow."""
    session = (SparkSession
        .builder
        .master("local[2]")
        .appName("LearningSparkV2Tests")
        .getOrCreate())
    yield session
    session.stop()
