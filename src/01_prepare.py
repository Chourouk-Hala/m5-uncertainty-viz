"""Step 1: CA_1 sales from wide to long, with calendar and lag features (PySpark, local mode).
Writes data/processed/ca1_long.parquet."""
import os
import sys

import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

from common import CALENDAR_COLS, ID_COLS, LAST_DAY, MIN_LAG, PROCESSED, RAW, STORE

DAY_COLS = [f"d_{i}" for i in range(1, LAST_DAY + 1)]


def spark_session() -> SparkSession:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    return (SparkSession.builder.master("local[*]").appName("m5-prepare")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.session.timeZone", "UTC")
            .getOrCreate())


def read_sales(spark: SparkSession) -> DataFrame:
    schema = StructType([StructField(c, StringType()) for c in ID_COLS + ["state_id"]]
                        + [StructField(c, IntegerType()) for c in DAY_COLS])
    return spark.read.csv(str(RAW / "sales_train_evaluation.csv"), header=True, schema=schema)


def read_calendar(spark: SparkSession) -> DataFrame:
    cal = spark.read.csv(str(RAW / "calendar.csv"), header=True, inferSchema=True)
    return cal.select("d", F.to_date("date").alias("date"), "wday", "month", "year",
                      F.coalesce("event_name_1", F.lit("none")).alias("event_name_1"),
                      F.col("snap_CA").cast("int").alias("snap_CA"))


def to_long(sales: DataFrame) -> DataFrame:
    long = sales.filter(F.col("store_id") == STORE).unpivot(ID_COLS, DAY_COLS, "d", "sales")
    return long.withColumn("day", F.substring("d", 3, 10).cast("int"))


def add_lags(df: DataFrame) -> DataFrame:
    # rolling means stay null until the window is full
    w = Window.partitionBy("item_id").orderBy("day")

    def shifted_mean(width: int):
        frame = w.rowsBetween(-(MIN_LAG + width - 1), -MIN_LAG)
        return F.when(F.count("sales").over(frame) == width, F.avg("sales").over(frame))

    first_sale = F.min(F.when(F.col("sales") > 0, F.col("day"))).over(Window.partitionBy("item_id"))
    return (df.withColumn("lag_28", F.lag("sales", 28).over(w))
              .withColumn("lag_35", F.lag("sales", 35).over(w))
              .withColumn("roll_mean_7", shifted_mean(7))
              .withColumn("roll_mean_28", shifted_mean(28))
              .withColumn("first_sale_day", first_sale))


def build(spark: SparkSession) -> DataFrame:
    long = to_long(read_sales(spark)).join(F.broadcast(read_calendar(spark)), on="d", how="left")
    cols = ID_COLS + ["d", "day"] + CALENDAR_COLS + ["sales"]
    return add_lags(long.select(*cols))


def report(df: DataFrame) -> None:
    n_items = df.select("item_id").distinct().count()
    print(f"rows: {df.count():,}   items: {n_items:,}   days: {df.agg(F.min('day'), F.max('day')).first()}")
    print(f"dates: {df.agg(F.min('date'), F.max('date')).first()}")
    print("rows per department:")
    df.groupBy("dept_id").agg(F.countDistinct("item_id").alias("items"), F.sum("sales").alias("units"),
                              F.round(F.avg((F.col("sales") == 0).cast("int")), 3).alias("zero_share")) \
      .orderBy("dept_id").show(truncate=False)
    print("null counts (expected: lag_28 = 28 per item, lag_35 = 35, roll_mean_7 = 34, roll_mean_28 = 55):")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c)
               for c in ["date", "lag_28", "lag_35", "roll_mean_7", "roll_mean_28"]]).show()
    print("sample (FOODS_3_090, first test days):")
    df.filter((F.col("item_id") == "FOODS_3_090") & (F.col("day").between(1912, 1916))) \
      .select("item_id", "d", "date", "wday", "event_name_1", "snap_CA", "sales",
              "lag_28", "lag_35", "roll_mean_7", "roll_mean_28").show()


def write_parquet(df: DataFrame, out) -> None:
    # Spark's own writer needs winutils/hadoop.dll on Windows, so go through Arrow, one dept at a time
    # (a single toArrow() of the whole table runs out of driver memory).
    out.parent.mkdir(parents=True, exist_ok=True)
    df = df.drop("id", "store_id", "d")
    depts = sorted(r[0] for r in df.select("dept_id").distinct().collect())
    n_rows, writer = 0, None
    for dept in depts:
        table = df.filter(F.col("dept_id") == dept).orderBy("item_id", "day").toArrow()
        writer = writer or pq.ParquetWriter(out, table.schema)
        writer.write_table(table)
        n_rows += table.num_rows
    writer.close()
    print(f"written: {out} ({n_rows:,} rows, {out.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    spark = spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    df = build(spark).cache()
    report(df)
    write_parquet(df, PROCESSED / "ca1_long.parquet")
    spark.stop()


if __name__ == "__main__":
    main()
