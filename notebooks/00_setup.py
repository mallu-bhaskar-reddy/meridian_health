# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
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

# COMMAND ----------

# expected = ["bad_records", "claims", "claims_csv", "claims_daily", "encounters", "feedback", "fhir",
# "fhir_multiline", "lab_results", "patients", "pharmacy", "reference", "streaming",
# "text", "vitals", "wide"]

# COMMAND ----------

# found = sorted(f.name.rstrip("/") for f in dbutils.fs.ls(RAW))
# missing = [name for name in expected if name not in found]
# print("Found:", found)
# if missing:
#     raise FileNotFoundError(f"Upload incomplete, missing folders under {RAW}: {missing}")
# print("All 16 dataset folders are in place.")

# COMMAND ----------

# %fs
# ls /Volumes/hc_dev/pyspark_lab/raw/claims

# COMMAND ----------

# print(dbutils.fs.head(f'{RAW}/reference/hospitals.csv', 400))

# COMMAND ----------

# print(dbutils.fs.help())

# COMMAND ----------

# print(dbutils.fs.help('cp'))

# COMMAND ----------

# hospital = spark.read.format('csv').option('header', 'true').load(f'{RAW}/reference/hospitals.csv')

# hospital.show(3, truncate = False)
# hospital.show(1, vertical = True)

# COMMAND ----------

# display(hospital)

# COMMAND ----------

# dbutils.widgets.text('hospital_id', 'HYD01', 'hospital')
# hid = dbutils.widgets.get('hospital_id')

# COMMAND ----------

# doctors = spark.read.format('csv').option('header', True).option('inferSchema', True).load(f'{RAW}/reference/doctors.csv')
#print(f"Doctors at {hid}:", doctors.filter(doctors.hospital_id == hid).count())

# COMMAND ----------

# ref_files = ["hospitals", "departments", "payers", "doctors", "icd10_codes", "procedure_codes",
# "drug_catalog"]
# for name in ref_files:
#     df = spark.read.format('csv').option('header', 'true') \
#         .option('inferSchema', 'true') \
#         .load(f'{RAW}/reference/{name}.csv')
#     print(f"{name:<16} rows={df.count():>4} {df.schema.simpleString()}")

# COMMAND ----------

# patients = spark.read.format('csv') \
#     .option('header', True) \
#         .option('inferSchema', True) \
#         .load(f'{RAW}/patients/patients.csv')

# patients.printSchema()
# print(f"Patients: {patients.count()}")


# COMMAND ----------

# encounters = spark.read.format('csv') \
#     .option('header', True) \
#         .option('inferShcema', True) \
#             .load(f'{RAW}/encounters/encounters.csv')
# encounters.printSchema()
# print(f"Encounters: {encounters.count()}")

# COMMAND ----------

# claims = spark.read.parquet(f"{RAW}/claims")
# claims.printSchema()
# print("claims rows:", claims.count(), "| files:", len(dbutils.fs.ls(f"{RAW}/claims")))

# COMMAND ----------

# dirty = spark.read.option("header", True).csv(f"{RAW}/patients/patients_dirty.csv")
# claims_csv = spark.read.option("header", True).csv(f"{RAW}/claims_csv/claims_2026_11.csv")
# bad = spark.read.option("header", True).csv(f"{RAW}/bad_records/claims_bad.csv")

# for lable, df in [('patients_dirty', dirty),('claims_csv', claims_csv),('claims_bad', bad)]:
#     print(f"{lable:<15}:  Rows: {df.count():>6}, Columns: {len(df.columns)}")

# COMMAND ----------

# daily = spark.read.format('csv').option('header', True).option('inferSchema', True).load(f'{RAW}/claims_daily/')
# display(daily.groupBy('ingest_date').count().orderBy('ingest_date'))

# COMMAND ----------

# for d in dbutils.fs.ls(f'{RAW}/claims_daily/'):
#     fp  = dbutils.fs.ls(d.path)[0]
#     print(d.name.rstrip('/'), "-->", dbutils.fs.head(fp.path, 200).splitlines()[0])

# COMMAND ----------

# labs = spark.read.format('json').load(f'{RAW}/lab_results')
# labs.printSchema()
# print(f'Number of records: {labs.count()}')
# display(labs)

# COMMAND ----------

# vitals = spark.read.format('json').load(f'{RAW}/vitals')
# vitals.printSchema()

# print('Number of records:', vitals.count(), '| Heartbeat rows(patient_id 0:)', vitals.filter(vitals.patient_id == 0).count())

# COMMAND ----------

# fhir = spark.read.format('json').load(f'{RAW}/fhir')
# fhir.printSchema()
# print(f'Number of records: {fhir.count()}')

# COMMAND ----------

# fhir_ml = spark.read.format('json').option('multiLine', True).load(f'{RAW}/fhir_multiline')
# fhir_ml.printSchema()
# print(f'Number of records: {fhir_ml.count()}')

# COMMAND ----------

# pharmacy = spark.read.json(f"{RAW}/pharmacy")
# pharmacy.printSchema()
# print("pharmacy orders:", pharmacy.count())

# COMMAND ----------

# beds = spark.read.json(f"{RAW}/streaming/bed_events")
# wide = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/wide/monthly_revenue_wide.csv")
# feedback = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/feedback/patient_feedback.csv")
# notes = spark.read.text(f"{RAW}/text/discharge_notes.txt")

# COMMAND ----------

# print("bed_events files:", len(dbutils.fs.ls(f"{RAW}/streaming/bed_events")), "rows:", beds.count())
# print("bed_events schema:", beds.schema.simpleString())
# print("wide rows:", wide.count(), "columns:", len(wide.columns), wide.columns[:5], "...")
# print("feedback rows:", feedback.count(), feedback.schema.simpleString())
# print("discharge_notes lines:", notes.count(), notes.schema.simpleString())

# COMMAND ----------

# dbutils.fs.ls(f'{RAW}')

# COMMAND ----------

# inventory_rows = [
# ("claims", "parquet", claims.count()), ("claims_csv", "csv", claims_csv.count()),
# ("claims_daily", "csv", daily.count()), ("bad_records", "csv", bad.count()),
# ("patients", "csv", patients.count()), ("patients_dirty", "csv", dirty.count()),
# ("encounters", "csv", encounters.count()), ("lab_results", "json", labs.count()),
# ("vitals", "json", vitals.count()), ("fhir", "json", fhir.count()),
# ("fhir_multiline", "json (multiLine)", fhir_ml.count()), ("pharmacy", "json", pharmacy.count()),
# ("streaming/bed_events", "json", beds.count()), ("wide", "csv", wide.count()),
# ("feedback", "csv", feedback.count()), ("text", "text", notes.count()),
# ]
# inventory = spark.createDataFrame(inventory_rows, "dataset STRING, format STRING, row_count LONG")
# inventory.write.mode("overwrite").saveAsTable(tname("ch02_dataset_inventory"))
# print("saved", tname("ch02_dataset_inventory"))   

# COMMAND ----------

# %sql

# select dataset, format, row_count
# from hc_dev.pyspark_lab.ch02_dataset_inventory
# order by row_count DESC;

# COMMAND ----------


