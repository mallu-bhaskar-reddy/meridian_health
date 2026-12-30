# Databricks notebook source
# MAGIC %md
# MAGIC # Chapter 2: Your lab: workspace, compute, notebooks, volumes and the datasets
# MAGIC Problem statements 2.1 to 2.10. Run `00_setup` first (the next cell does it).
# MAGIC Before you run this notebook, create the catalog, schema and volumes and upload the `datasets` folder (Chapter 2, sections 2.2 and 2.3).

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.1: Create the lab objects in SQL
# MAGIC Create catalog `hc_dev` (if you are allowed to), schema `pyspark_lab` and the volumes `raw` and `work`. Safe to rerun.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Databricks-only: Unity Catalog catalog and volumes
# MAGIC CREATE CATALOG IF NOT EXISTS hc_dev COMMENT 'Development catalog for the PySpark guide';
# MAGIC CREATE SCHEMA IF NOT EXISTS hc_dev.pyspark_lab COMMENT 'Lab tables for the PySpark guide';
# MAGIC CREATE VOLUME IF NOT EXISTS hc_dev.pyspark_lab.raw COMMENT 'Uploaded sample datasets (read-only by convention)';
# MAGIC CREATE VOLUME IF NOT EXISTS hc_dev.pyspark_lab.work COMMENT 'Scratch files written by the labs';
# MAGIC SHOW VOLUMES IN hc_dev.pyspark_lab;

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.2: Check the upload landed in the right place
# MAGIC The folders (`claims`, `vitals`, ...) must sit directly under `RAW`, not under `RAW/datasets`. List the volume and stop with a clear message if something is missing.

# COMMAND ----------

expected = ["bad_records", "claims", "claims_csv", "claims_daily", "encounters", "feedback", "fhir",
            "fhir_multiline", "lab_results", "patients", "pharmacy", "reference", "streaming",
            "text", "vitals", "wide"]

found = sorted(f.name.rstrip("/") for f in dbutils.fs.ls(RAW))
missing = [name for name in expected if name not in found]
print("Found:", found)
if missing:
    raise FileNotFoundError(f"Upload incomplete, missing folders under {RAW}: {missing}")
print("All 16 dataset folders are in place.")

# COMMAND ----------

# MAGIC %fs
# MAGIC ls /Volumes/hc_dev/pyspark_lab/raw/claims
# MAGIC # Databricks-only: %fs magic command

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.3: Peek inside a file without Spark
# MAGIC Before you choose reader options, look at the first bytes of a raw file with `dbutils.fs.head`.

# COMMAND ----------

print(dbutils.fs.head(f"{RAW}/reference/hospitals.csv", 400))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.4: display() versus show()
# MAGIC Show the hospitals table both ways and see the difference: `display()` is the Databricks interactive grid, `show()` is plain text from open-source Spark.

# COMMAND ----------

hospitals = (spark.read.option("header", True).option("inferSchema", True)
             .csv(f"{RAW}/reference/hospitals.csv"))
hospitals.show(3, truncate=False)          # text, first 3 rows
hospitals.show(1, vertical=True)           # one row, one line per column

# COMMAND ----------

display(hospitals)                          # interactive grid on Databricks

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.5: Make the notebook reusable with a widget
# MAGIC Analysts want to pick a hospital at the top of the notebook instead of editing code. Add a text widget and use its value in a filter.

# COMMAND ----------

dbutils.widgets.text("hospital_id", "HYD01", "Hospital")
hid = dbutils.widgets.get("hospital_id")

doctors = (spark.read.option("header", True).option("inferSchema", True)
           .csv(f"{RAW}/reference/doctors.csv"))
print(f"Doctors at {hid}:", doctors.filter(doctors.hospital_id == hid).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.6: Tour the reference data
# MAGIC Read all seven reference CSV files, and print the row count and the inferred schema of each in one compact line.

# COMMAND ----------

ref_files = ["hospitals", "departments", "payers", "doctors", "icd10_codes", "procedure_codes", "drug_catalog"]
for name in ref_files:
    df = (spark.read.option("header", True).option("inferSchema", True)
          .csv(f"{RAW}/reference/{name}.csv"))
    print(f"{name:<16} rows={df.count():>4}  {df.schema.simpleString()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.7: Tour patients, encounters and claims
# MAGIC Print the schema and row count of the three core tables, and notice which columns came in as strings.

# COMMAND ----------

patients = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/patients/patients.csv")
patients.printSchema()
print("patients rows:", patients.count())

# COMMAND ----------

encounters = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/encounters/encounters.csv")
encounters.printSchema()
print("encounters rows:", encounters.count())

# COMMAND ----------

claims = spark.read.parquet(f"{RAW}/claims")
claims.printSchema()
print("claims rows:", claims.count(), "| files:", len(dbutils.fs.ls(f"{RAW}/claims")))

# COMMAND ----------

dirty = spark.read.option("header", True).csv(f"{RAW}/patients/patients_dirty.csv")
claims_csv = spark.read.option("header", True).csv(f"{RAW}/claims_csv/claims_2026_11.csv")
bad = spark.read.option("header", True).csv(f"{RAW}/bad_records/claims_bad.csv")
for label, df in [("patients_dirty", dirty), ("claims_csv", claims_csv), ("bad_records", bad)]:
    print(f"{label:<15} rows={df.count():>6}  columns={len(df.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.8: Tour the daily feed and see the schema drift
# MAGIC The claims_daily folder has one sub-folder per day. Count rows per `ingest_date` (Spark adds that column from the folder names) and print each day's header line.

# COMMAND ----------

daily = spark.read.option("header", True).csv(f"{RAW}/claims_daily")
display(daily.groupBy("ingest_date").count().orderBy("ingest_date"))

# COMMAND ----------

for d in dbutils.fs.ls(f"{RAW}/claims_daily"):
    f = dbutils.fs.ls(d.path)[0]
    print(d.name.rstrip("/"), "->", dbutils.fs.head(f.path, 200).splitlines()[0])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.9: Tour the JSON datasets
# MAGIC Lab results, vitals, FHIR bundles and pharmacy orders are JSON. Print their schemas (top levels only for the deep ones) and row counts, and count the vitals heartbeat rows.

# COMMAND ----------

labs = spark.read.json(f"{RAW}/lab_results")
labs.printSchema()
print("lab_results rows:", labs.count())

# COMMAND ----------

vitals = spark.read.json(f"{RAW}/vitals")
vitals.printSchema()
print("vitals rows:", vitals.count(), "| heartbeat rows (patient_id 0):", vitals.filter("patient_id = 0").count())

# COMMAND ----------

fhir = spark.read.json(f"{RAW}/fhir")
fhir.printSchema(level=3)
print("fhir bundles:", fhir.count())

fhir_ml = spark.read.option("multiLine", True).json(f"{RAW}/fhir_multiline")
print("fhir_multiline bundles:", fhir_ml.count())

# COMMAND ----------

pharmacy = spark.read.json(f"{RAW}/pharmacy")
pharmacy.printSchema()
print("pharmacy orders:", pharmacy.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 2.10: Tour the rest and save an inventory table
# MAGIC Count the streaming files, the wide revenue table, the feedback and the text notes, then save one inventory table that lists every dataset with its format and row count.

# COMMAND ----------

beds = spark.read.json(f"{RAW}/streaming/bed_events")
wide = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/wide/monthly_revenue_wide.csv")
feedback = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/feedback/patient_feedback.csv")
notes = spark.read.text(f"{RAW}/text/discharge_notes.txt")

print("bed_events files:", len(dbutils.fs.ls(f"{RAW}/streaming/bed_events")), "rows:", beds.count())
print("bed_events schema:", beds.schema.simpleString())
print("wide rows:", wide.count(), "columns:", len(wide.columns), wide.columns[:5], "...")
print("feedback rows:", feedback.count(), feedback.schema.simpleString())
print("discharge_notes lines:", notes.count(), notes.schema.simpleString())

# COMMAND ----------

inventory_rows = [
    ("claims", "parquet", claims.count()), ("claims_csv", "csv", claims_csv.count()),
    ("claims_daily", "csv", daily.count()), ("bad_records", "csv", bad.count()),
    ("patients", "csv", patients.count()), ("patients_dirty", "csv", dirty.count()),
    ("encounters", "csv", encounters.count()), ("lab_results", "json", labs.count()),
    ("vitals", "json", vitals.count()), ("fhir", "json", fhir.count()),
    ("fhir_multiline", "json (multiLine)", fhir_ml.count()), ("pharmacy", "json", pharmacy.count()),
    ("streaming/bed_events", "json", beds.count()), ("wide", "csv", wide.count()),
    ("feedback", "csv", feedback.count()), ("text", "text", notes.count()),
]
inventory = spark.createDataFrame(inventory_rows, "dataset STRING, format STRING, row_count LONG")
inventory.write.mode("overwrite").saveAsTable(tname("ch02_dataset_inventory"))
print("saved", tname("ch02_dataset_inventory"))

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT dataset, format, row_count
# MAGIC FROM hc_dev.pyspark_lab.ch02_dataset_inventory
# MAGIC ORDER BY row_count DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ### Extra: other magic commands
# MAGIC `%sh` runs a shell on the driver node. It is shown here for reference.

# COMMAND ----------

# MAGIC %sh
# MAGIC # Databricks-only: shell on the driver node
# MAGIC ls -la /Volumes/hc_dev/pyspark_lab/raw | head
