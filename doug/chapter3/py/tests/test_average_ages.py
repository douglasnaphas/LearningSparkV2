from average_ages import average_ages


def test_average_ages_from_the_book(spark):
    dataRDD = spark.sparkContext.parallelize([("Brooke", 20), ("Denny", 31),
        ("Jules", 30), ("TD", 35), ("Brooke", 25)])

    result = dict(average_ages(dataRDD).collect())

    assert result == {"Brooke": 22.5, "Denny": 31.0, "Jules": 30.0, "TD": 35.0}
