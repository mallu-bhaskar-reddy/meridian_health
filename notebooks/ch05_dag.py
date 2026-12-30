# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Chapter 5: Lazy evaluation and DAG execution
# MAGIC Problem statements 5.1 to 5.9. Run `00_setup` first (the next cell does it).
# MAGIC Use the classic cluster `hc-pyspark-lab` (Dedicated access mode): the job counter below uses `spark.sparkContext`,
# MAGIC which Standard access mode and serverless do not offer. There, read the same numbers in the Spark UI or the query profile.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import time, io, contextlib
from pyspark.sql import functions as F

dbutils.fs.rm(f"{WORK}/ch05", True)   # start clean (idempotent notebook)

sc = spark.sparkContext               # classic compute only
tracker = sc.statusTracker()
_group_no = [0]

def count_jobs(label, action):
    """Run action() in its own job group and print the jobs, stages and tasks it launched."""
    _group_no[0] += 1
    group = f"ch05-{_group_no[0]}"
    sc.setJobGroup(group, label)
    start = time.time()
    try:
        result = action()
    finally:
        sc.setLocalProperty("spark.jobGroup.id", None)
    secs = time.time() - start
    lines, n_stages, n_skipped, n_tasks = [], 0, 0, 0
    job_ids = sorted(tracker.getJobIdsForGroup(group))
    for job_id in job_ids:
        parts = []
        for stage_id in sorted(tracker.getJobInfo(job_id).stageIds):
            info = tracker.getStageInfo(stage_id)
            if info is None:
                continue
            n_stages += 1
            if info.numCompletedTasks == 0:
                n_skipped += 1
                parts.append(f"stage {stage_id} skipped")
            else:
                n_tasks += info.numCompletedTasks
                parts.append(f"stage {stage_id}: {info.numTasks} task(s)")
        lines.append(f"  job {job_id}: " + ", ".join(parts))
    print(f"{label}: {len(job_ids)} job(s), {n_stages} stage(s) ({n_skipped} skipped), "
          f"{n_tasks} task(s) run, {secs:.2f} s")
    if lines:
        print("\n".join(lines))
    return result

def plan_text(df, mode="simple"):
    """Return what df.explain(mode) prints, as a string."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.1: Prove that transformations are lazy
# MAGIC Finance wants paid claim lines from 2026 with a net amount column. Build the pipeline, time it,
# MAGIC and show that Spark ran no job until an action asked for a result.

# COMMAND ----------

claims = count_jobs("read claims (Parquet)", lambda: spark.read.parquet(f"{RAW}/claims"))

# COMMAND ----------

def build_pipeline():
    return (claims
            .filter((F.col("claim_status") == "PAID") & (F.col("service_date") >= F.lit("2026-01-01").cast("date")))
            .withColumn("net_inr", F.col("billed_amount") - F.col("paid_amount"))
            .select("claim_id", "line_no", "hospital_id", "payer_id", "paid_amount", "net_inr"))

paid_2026 = count_jobs("three transformations", build_pipeline)

# COMMAND ----------

n = count_jobs("count() action", lambda: paid_2026.count())
print("paid 2026 claim lines:", n)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.2: Lazy execution, eager analysis
# MAGIC A colleague misspells a column. Show when the error appears on classic compute, and explain why it can
# MAGIC appear later on Standard access mode and serverless (Spark Connect).

# COMMAND ----------

try:
    bad = claims.filter(F.col("paid_amt") > 0)      # the column is paid_amount
    print("no error yet")
except Exception as e:
    print(type(e).__name__, "raised at transformation time:")
    print(str(e).splitlines()[0][:150])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.3: Read the lineage of a DataFrame
# MAGIC Before running anything, print the logical plans Spark keeps for `paid_2026`: what was asked (analyzed)
# MAGIC and what Catalyst will really do (optimized).

# COMMAND ----------

txt = plan_text(paid_2026, "extended")
start = txt.index("== Analyzed Logical Plan ==")
print(txt[start:txt.index("== Physical Plan ==")])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.4: Narrow or wide? Find the shuffles
# MAGIC For twelve common operations, decide whether Spark must move rows between partitions (a wide dependency,
# MAGIC an Exchange in the plan) or can work partition by partition (narrow). Check each answer in the physical plan.

# COMMAND ----------

import time, io, contextlib
from pyspark.sql import functions as F
from pyspark.sql.functions import col
def plan_text(df, mode="simple"):
    """Return what df.explain(mode) prints, as a string."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()

# COMMAND ----------

from pyspark.sql import Window

hospitals = spark.read.option("header", True).csv(f"{RAW}/reference/hospitals.csv")
encounters = spark.read.option("header", True).csv(f"{RAW}/encounters/encounters.csv")
claims = spark.read.parquet(f"{RAW}/claims")

ops = {
    "filter":               claims.filter(F.col("claim_status") == "DENIED"),
    "select / withColumn":  claims.withColumn("yr", F.year("service_date")).select("claim_id", "yr"),
    "union":                claims.union(claims),
    "coalesce(1)":          claims.coalesce(1),
    "repartition(4)":       claims.repartition(4),
    "groupBy().agg()":      claims.groupBy("payer_id").agg(F.sum("paid_amount")),
    "distinct()":           claims.select("patient_id").distinct(),
    "orderBy()":            claims.orderBy("paid_amount"),
    "join small (hospitals)": claims.join(hospitals, "hospital_id"),
    "join big (encounters)":  claims.join(encounters, "encounter_id"),
    "window partitionBy":   claims.withColumn("rn", F.row_number().over(
                                Window.partitionBy("patient_id").orderBy("service_date"))),
    "limit(10)":            claims.limit(10),
}
print(f"{'operation':24} {'shuffle Exchange':17} {'broadcast':9}")
for name, df in ops.items():
    p = plan_text(df)
    shuffle = "Exchange hashpartitioning" in p or "Exchange rangepartitioning" in p \
        or "Exchange RoundRobinPartitioning" in p or "Exchange SinglePartition" in p
    print(f"{name:24} {('yes' if shuffle else 'no'):17} {('yes' if 'BroadcastExchange' in p else 'no'):9}")

# COMMAND ----------

print(plan_text(ops["join big (encounters)"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.5: The worked example, from code to DAG
# MAGIC Paid amount and line count per hospital for 2026: claims, filter, join hospitals, group by hospital name,
# MAGIC write a Delta table. Predict the stages, then check the plan and the jobs Spark ran.

# COMMAND ----------

hospital_paid = (claims
    .filter((F.col("claim_status") == "PAID") & (F.col("service_date") >= F.lit("2026-01-01").cast("date")))
    .join(hospitals, "hospital_id")
    .groupBy("hospital_name")
    .agg(F.sum("paid_amount").alias("paid_inr"), F.count("*").alias("lines")))

hospital_paid.explain()

# COMMAND ----------

count_jobs("write Delta table", lambda: hospital_paid.write.mode("overwrite")
           .saveAsTable(tname("ch05_hospital_paid_2026")))

# COMMAND ----------

display(spark.table(tname("ch05_hospital_paid_2026")).orderBy(F.desc("paid_inr")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.6: Draw the DAG of RDDs behind the plan
# MAGIC Show the RDD lineage Spark builds from the physical plan and mark where one stage ends and the next begins.

# COMMAND ----------

rdd_dag = hospital_paid._jdf.queryExecution().toRdd().toDebugString()   # internal API, classic compute only
print(rdd_dag)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.7: Find the actions that hide
# MAGIC Some calls look harmless but start jobs (schema inference, headers, show, toPandas, isEmpty).
# MAGIC Others look heavy but run nothing. Count the jobs each one starts.

# COMMAND ----------

count_jobs("read CSV, header only", lambda: spark.read.option("header", True).csv(f"{RAW}/encounters"))
enc = count_jobs("read CSV, inferSchema", lambda: spark.read.option("header", True)
                 .option("inferSchema", True).csv(f"{RAW}/encounters"))
labs = count_jobs("read JSON, no schema", lambda: spark.read.json(f"{RAW}/lab_results"))
count_jobs("read JSON, explicit schema", lambda: spark.read
           .schema("patient_id LONG, test_code STRING, result_value STRING").json(f"{RAW}/lab_results"))

# COMMAND ----------

count_jobs("df.columns and printSchema", lambda: (enc.columns, enc.printSchema()))
count_jobs("show(3)", lambda: enc.filter(F.col("status") == "ADMITTED").show(3))
count_jobs("isEmpty()", lambda: enc.filter(F.col("hospital_id") == "PUN01").isEmpty())
count_jobs("first()", lambda: enc.first())
count_jobs("toPandas() of an aggregate", lambda: enc.groupBy("encounter_type").count().toPandas())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.8: Lineage and recomputation
# MAGIC Run the same aggregation twice through the same DataFrame object, then through a freshly built one.
# MAGIC Explain skipped stages and what Spark would do if shuffle files were lost.

# COMMAND ----------

payer_paid = claims.groupBy("payer_id").agg(F.sum("paid_amount").alias("paid_inr"))
count_jobs("payer_paid.collect() first time", lambda: payer_paid.collect())
count_jobs("payer_paid.collect() again", lambda: payer_paid.collect())
count_jobs("same logic, new DataFrame", lambda: claims.groupBy("payer_id")
           .agg(F.sum("paid_amount").alias("paid_inr")).collect())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 5.9: A lineage that grows in a loop
# MAGIC A daily job unions seven claims_daily files one by one in a Python loop and adds a column each time.
# MAGIC Measure how the plan grows and why long lineages hurt (driver planning time, recomputation on failure).

# COMMAND ----------

days = sorted(f.name.rstrip("/") for f in dbutils.fs.ls(f"{RAW}/claims_daily"))
acc = None
for i, d in enumerate(days, start=1):
    day = (spark.read.option("header", True).csv(f"{RAW}/claims_daily/{d}")
           .select("claim_id", "hospital_id").withColumn("load_no", F.lit(i)))
    acc = day if acc is None else acc.unionByName(day)
    t0 = time.time()
    lines = len(plan_text(acc, "extended").splitlines())
    print(f"after {d}: extended plan {lines:3d} lines, explain took {time.time() - t0:.2f} s")

# COMMAND ----------

loop = claims.select("claim_id", "paid_amount")
for i in range(60):
    loop = loop.withColumn(f"c{i}", F.col("paid_amount") * i)
    if i in (9, 29, 59):
        t0 = time.time()
        n_lines = len(plan_text(loop, "extended").splitlines())
        print(f"{i + 1:2d} withColumn calls: {n_lines:4d} plan lines, {time.time() - t0:.2f} s to analyze and print")
