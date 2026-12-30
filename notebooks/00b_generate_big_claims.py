# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 00b_generate_big_claims: a large, deliberately skewed claims table
# MAGIC Builds `hc_dev.pyspark_lab.claims_big` with `spark.range`, so you can see partitions, shuffles, skew and spill
# MAGIC at a size where they matter (Part VI, Chapters 29 to 33). Nothing is read from files: every column is generated.
# MAGIC Skew built in on purpose: HYD01 about 55% of rows, payer PY04 about 45%, doctor P00007 about 7.5%,
# MAGIC and about 8% of rows with `patient_id = 0` (an "unknown patient" placeholder from a broken feed).
# MAGIC Widget `rows`: 20,000,000 by default on Databricks (about 1 GB of Delta). A local open-source run uses 200,000
# MAGIC unless you set the environment variable `PSG_BIG_ROWS`.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import os
from pyspark.sql import functions as F

dbutils.widgets.text("rows", "20000000", "Rows to generate")
rows = int(dbutils.widgets.get("rows"))
if CATALOG == "spark_catalog":      # local open-source run (see Chapter 2): keep it small
    rows = int(os.environ.get("PSG_BIG_ROWS", "200000"))
print(f"Generating {rows:,} claim lines into {tname('claims_big')}")

# COMMAND ----------

def claims_big_df(rows, parts=16):
    """Skewed synthetic claim lines. Same recipe is reused in Chapter 31 if the table is missing."""
    procs = ["PR100", "PR110", "PR200", "PR210", "PR220", "PR300", "PR310", "PR320", "PR400", "PR410", "PR420",
             "PR430", "PR500", "PR510", "PR520", "PR530", "PR600", "PR610", "PR700", "PR710", "PR800", "PR900"]
    # Draw each random number ONCE into a column. Re-using F.rand(seed) inside a when() chain would
    # draw a new value for every branch that is evaluated, which breaks the percentages.
    u = (spark.range(0, rows, 1, parts)
         .select("id", *[F.rand(s).alias(f"u{s}") for s in range(11, 21)]))
    hospital = (F.when(F.col("u11") < 0.55, "HYD01").when(F.col("u11") < 0.68, "BLR01")
                 .when(F.col("u11") < 0.80, "CHN01").when(F.col("u11") < 0.88, "PUN01")
                 .when(F.col("u11") < 0.94, "KDP01").otherwise("VJA01"))
    payer = (F.when(F.col("u12") < 0.45, "PY04").when(F.col("u12") < 0.57, "PY01").when(F.col("u12") < 0.67, "PY02")
              .when(F.col("u12") < 0.76, "PY06").when(F.col("u12") < 0.84, "PY05").when(F.col("u12") < 0.91, "PY07")
              .when(F.col("u12") < 0.97, "PY03").otherwise("PY08"))
    patient = F.when(F.col("u13") < 0.08, F.lit(0)).otherwise(F.floor(F.col("u14") * 20000) + 1).cast("long")
    doctor = F.when(F.col("u15") < 0.075, "P00007").otherwise(
        F.concat(F.lit("P"), F.lpad((F.floor(F.col("u16") * 150) + 1).cast("string"), 5, "0")))
    status = (F.when(F.col("u17") < 0.68, "PAID").when(F.col("u17") < 0.80, "PENDING")
               .when(F.col("u17") < 0.90, "PARTIAL").otherwise("DENIED"))
    proc = F.element_at(F.array(*[F.lit(p) for p in procs]), (F.floor(F.col("u18") * 22) + 1).cast("int"))
    sdate = F.date_add(F.lit("2024-01-01").cast("date"), F.floor(F.col("u19") * 1066).cast("int"))
    billed = (F.lit(500) + F.pow(F.col("u20"), 3) * 200000).cast("decimal(12,2)")
    out = u.select(F.col("id").alias("claim_line_id"),
                   F.concat(F.lit("B"), F.lpad((F.col("id") / 3).cast("long").cast("string"), 9, "0")).alias("claim_id"),
                   patient.alias("patient_id"), hospital.alias("hospital_id"), doctor.alias("doctor_id"),
                   payer.alias("payer_id"), proc.alias("procedure_code"), sdate.alias("service_date"),
                   billed.alias("billed_amount"), status.alias("claim_status"))
    paid = (F.when(F.col("claim_status") == "PAID", F.col("billed_amount") * 0.85)
             .when(F.col("claim_status") == "PARTIAL", F.col("billed_amount") * 0.5)
             .when(F.col("claim_status") == "DENIED", F.lit(0)))
    return out.withColumn("paid_amount", paid.cast("decimal(12,2)"))

# COMMAND ----------

big = claims_big_df(rows)
(big.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(tname("claims_big")))
print("written", spark.table(tname("claims_big")).count(), "rows")

# COMMAND ----------

# Check the skew you just built: share of rows per hospital and the junk key patient_id = 0
cb = spark.table(tname("claims_big"))
total = cb.count()
display(cb.groupBy("hospital_id").count()
          .withColumn("pct", F.round(F.col("count") * 100 / total, 1)).orderBy(F.desc("count")))

# COMMAND ----------

display(cb.select(F.round(F.avg((F.col("patient_id") == 0).cast("int")) * 100, 1).alias("pct_patient_0"),
                  F.round(F.avg((F.col("payer_id") == "PY04").cast("int")) * 100, 1).alias("pct_PY04"),
                  F.round(F.avg((F.col("doctor_id") == "P00007").cast("int")) * 100, 1).alias("pct_P00007")))

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT claim_status, count(*) AS lines, sum(paid_amount) AS paid
# MAGIC FROM hc_dev.pyspark_lab.claims_big GROUP BY claim_status ORDER BY lines DESC
