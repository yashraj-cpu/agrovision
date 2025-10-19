from pyspark.sql import SparkSession
from pyspark.sql.functions import to_date, col

def run_etl(input_path, output_path):
    spark = SparkSession.builder.appName("agro_etl").getOrCreate()
    df = spark.read.csv(input_path, header=True, inferSchema=True)
    df = df.withColumn("date", to_date(col("date"), "yyyy-MM-dd")).dropna()
    df.write.mode("overwrite").parquet(output_path)
    spark.stop()

if __name__ == "__main__":
    run_etl("data/raw/sample_weather.csv", "data/processed/weather/")
