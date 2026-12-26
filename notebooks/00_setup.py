# Databricks notebook source
# MAGIC %md
# MAGIC # 00_setup: shared settings for every lab notebook
# MAGIC Run this once per session with `%run ./00_setup` at the top of each chapter notebook.
# MAGIC It creates the lab schema and the two volumes, and defines `CATALOG`, `SCHEMA`, `RAW`, `WORK` and `tname()`.
# MAGIC Before the first run, upload the `datasets` folder into the `raw` volume (see Chapter 2 of the guide).

# COMMAND ----------

CATALOG = "hc_dev"          # change to your own catalog if needed
SCHEMA = "pyspark_lab"
RAW = f"/Volumes/{CATALOG}/{SCHEMA}/raw"     # read-only sample datasets live here
WORK = f"/Volumes/{CATALOG}/{SCHEMA}/work"   # scratch area for files your labs write

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.raw")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.work")
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

def tname(name):
    """Full three-level table name, for example tname('claims_silver') -> hc_dev.pyspark_lab.claims_silver"""
    return f"{CATALOG}.{SCHEMA}.{name}"

print(f"Ready: catalog={CATALOG} schema={SCHEMA} RAW={RAW} WORK={WORK}")

# COMMAND ----------

# Quick check that the datasets were uploaded
display(dbutils.fs.ls(RAW))
