# Databricks notebook source
# MAGIC %md
# MAGIC # Chapter 1: Spark and PySpark on Azure Databricks: the big picture
# MAGIC Problem statements 1.1 to 1.8. Run `00_setup` first (the next cell does it).
# MAGIC Works on serverless, Standard and Dedicated access mode (cells that need Dedicated say so).

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.1: Your first PySpark program: claim lines per hospital
# MAGIC Finance wants to know how many claim lines each Meridian Health hospital produced.
# MAGIC Read the claims Parquet files, count lines per `hospital_id` and sort from largest to smallest.

# COMMAND ----------

from pyspark.sql import functions as F

claims = spark.read.parquet(f"{RAW}/claims")          # transformation: nothing runs yet
per_hospital = (claims
                .groupBy("hospital_id")                 # transformation
                .count()                                # transformation (count per group)
                .orderBy(F.col("count").desc()))        # transformation
display(per_hospital)                                   # action: now Spark runs a job

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.2: Turn counts into a share of the total
# MAGIC Management says "Hyderabad is more than half of our claims". Prove it: add the share of all claim lines per hospital, as a percentage with one decimal.

# COMMAND ----------

total = claims.count()                                  # action: a single number comes back to the driver
print(f"Total claim lines: {total:,}")

share = per_hospital.withColumn("pct_of_lines", F.round(F.col("count") * 100.0 / total, 1))
display(share)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.3: Add hospital names from the reference data
# MAGIC Reports must show names, not codes. Join the per-hospital counts to `reference/hospitals.csv` and show name, city and count.

# COMMAND ----------

hospitals = (spark.read
             .option("header", True)
             .option("inferSchema", True)
             .csv(f"{RAW}/reference/hospitals.csv"))

report = (per_hospital
          .join(hospitals, on="hospital_id", how="inner")
          .select("hospital_id", "hospital_name", "city", "count")
          .orderBy(F.col("count").desc()))
display(report)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.4: The same question in Spark SQL
# MAGIC The SQL team wants the same numbers in SQL. Register the DataFrame as a temporary view and run the query with `spark.sql`, then in a `%sql` cell.

# COMMAND ----------

claims.createOrReplaceTempView("v_claims")
sql_result = spark.sql("""
    SELECT hospital_id, COUNT(*) AS lines
    FROM v_claims
    GROUP BY hospital_id
    ORDER BY lines DESC
""")
display(sql_result)

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT payer_id, COUNT(*) AS lines, ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 1) AS pct
# MAGIC FROM v_claims
# MAGIC GROUP BY payer_id
# MAGIC ORDER BY lines DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.5: Prove that Spark is lazy
# MAGIC Show that building a chain of transformations takes almost no time, and that the work happens only when an action runs.

# COMMAND ----------

import time

t0 = time.time()
paid_hyd = (claims
            .filter(F.col("hospital_id") == "HYD01")
            .filter(F.col("claim_status") == "PAID")
            .select("claim_id", "paid_amount"))
t1 = time.time()
n = paid_hyd.count()                                    # the action
t2 = time.time()
print(f"Building the plan took {t1 - t0:.3f} s, the count took {t2 - t1:.3f} s, rows = {n:,}")
print(type(paid_hyd))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.6: Look at the plan Spark built
# MAGIC Before trusting a job, a senior developer reads its plan. Print the physical plan of the per-hospital count and find the scan, the two aggregation steps and the shuffle.

# COMMAND ----------

per_hospital.explain()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.7: How is the work split? Partitions and the session
# MAGIC Find the Spark version, how many partitions the claims read produced and how many rows landed in each, using APIs that work on every access mode.

# COMMAND ----------

print("Spark version:", spark.version)
print("Shuffle partitions setting:", spark.conf.get("spark.sql.shuffle.partitions"))

rows_per_partition = (claims
                      .groupBy(F.spark_partition_id().alias("partition_id"))
                      .count()
                      .orderBy("partition_id"))
display(rows_per_partition)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 1.8: Classic PySpark or Spark Connect?
# MAGIC Your code may run through classic Py4J (Dedicated access mode) or through Spark Connect (serverless, Standard access mode, Databricks Connect). Print which one this session uses.

# COMMAND ----------

from pyspark.sql.utils import is_remote

print("Session class:", type(spark).__module__ + "." + type(spark).__name__)
print("Spark Connect session:", is_remote())

# COMMAND ----------

# Databricks-only: shows the Databricks Runtime version and the cluster's tag for Photon
print(spark.conf.get("spark.databricks.clusterUsageTags.sparkVersion", "serverless or not set"))
