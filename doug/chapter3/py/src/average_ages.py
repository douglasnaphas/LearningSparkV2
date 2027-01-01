# Example from p. 45 (early in Chapter 3): computing the average age per
# name with the low-level RDD API, to show how clunky it is next to the
# DataFrame API.
from pyspark.sql import SparkSession


def average_ages(dataRDD):
    """Given an RDD of (name, age) tuples, return an RDD of (name, average age)."""
    # Use map and reduceByKey transformations with their lambda
    # expressions to aggregate and then compute average
    agesRDD = (dataRDD
        .map(lambda x: (x[0], (x[1], 1)))
        .reduceByKey(lambda x, y: (x[0] + y[0], x[1] + y[1]))
        .map(lambda x: (x[0], x[1][0]/x[1][1])))
    return agesRDD


if __name__ == "__main__":
    spark = (SparkSession
        .builder
        .appName("PythonAverageAgesRDD")
        .getOrCreate())
    # The pyspark shell gives you sc for free; a standalone app has to
    # get it from the SparkSession.
    sc = spark.sparkContext

    # Create an RDD of tuples (name, age)
    dataRDD = sc.parallelize([("Brooke", 20), ("Denny", 31), ("Jules", 30),
        ("TD", 35), ("Brooke", 25)])

    # collect() is the action that actually triggers the computation;
    # reduceByKey doesn't guarantee key order, so sort for stable output.
    for name, avg_age in sorted(average_ages(dataRDD).collect()):
        print(f"{name}: {avg_age}")

    spark.stop()
