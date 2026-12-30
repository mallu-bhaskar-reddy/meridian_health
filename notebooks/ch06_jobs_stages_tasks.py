# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Chapter 6: Jobs, stages and tasks
# MAGIC Problem statements 6.1 to 6.10. Run `00_setup` first (the next cell does it).
# MAGIC Use `hc-pyspark-lab` (Dedicated access mode): the counters use `spark.sparkContext` and internal status stores,
# MAGIC which Standard access mode and serverless do not expose. Your job, stage and task numbers will differ
# MAGIC (Databricks uses 200 or `auto` shuffle partitions and more cores than the 2 used for the printed outputs).

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import time
from pyspark.sql import functions as F

dbutils.fs.rm(f"{WORK}/ch06", True)

sc = spark.sparkContext                 # classic compute only
tracker = sc.statusTracker()
_group_no = [0]

def count_jobs(label, action):
    """Run action() in its own job group and print the jobs, stages and tasks it launched."""
    _group_no[0] += 1
    group = f"ch06-{_group_no[0]}"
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
        lines.append(f"  job {job_id}: " + (", ".join(parts) or "no stages"))
    print(f"{label}: {len(job_ids)} job(s), {n_stages} stage(s) ({n_skipped} skipped), "
          f"{n_tasks} task(s) run, {secs:.2f} s")
    if lines:
        print("\n".join(lines))
    return result

# COMMAND ----------

def _seq(s):
    return [s.apply(i) for i in range(s.size())]

def sql_metrics(names=None):
    """Print the SQL / DataFrame tab metrics of the last query (internal API, classic compute only)."""
    store = spark._jsparkSession.sharedState().statusStore()
    last = _seq(store.executionsList())[-1]
    values = store.executionMetrics(last.executionId())
    print(f"query {last.executionId()}: {last.description()[:70]}")
    for node in _seq(store.planGraph(last.executionId()).allNodes()):
        shown = []
        for m in _seq(node.metrics()):
            v = values.get(m.accumulatorId())
            if v.isDefined() and (names is None or m.name() in names):
                shown.append(f"{m.name()}: {v.get()}".replace("\n", " "))
        if shown:
            print(f"  {node.name()}")
            for s in shown:
                print(f"      {s}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.1: One action, how many jobs?
# MAGIC The claims team asks "how many claim lines do we hold?". Count them, and explain why one `count()`
# MAGIC starts two jobs on Spark 4 with AQE on, but one job with two stages when AQE is off.

# COMMAND ----------

claims = spark.read.parquet(f"{RAW}/claims")
count_jobs("claims.count(), AQE on", lambda: claims.count())

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "false")
count_jobs("claims.count(), AQE off", lambda: claims.count())
spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

claims.groupBy().count().explain()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.2: Tasks are partitions
# MAGIC How many tasks does a scan of the claims files run, and how many rows does each task handle?
# MAGIC Change the partition count and watch the task count follow.

# COMMAND ----------

print("files:", [(f.name, round(f.size / 1024 / 1024, 1)) for f in dbutils.fs.ls(f"{RAW}/claims")])
print("defaultParallelism (total cores):", sc.defaultParallelism)
print("maxPartitionBytes:", spark.conf.get("spark.sql.files.maxPartitionBytes"))
print("partitions of the scan:", claims.rdd.getNumPartitions())

# COMMAND ----------

display(claims.groupBy(F.spark_partition_id().alias("partition")).count().orderBy("partition"))

# COMMAND ----------

count_jobs("repartition(6) then count", lambda: claims.repartition(6).count())
count_jobs("repartition(12) then count", lambda: claims.repartition(12).count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.3: Stages split at shuffles
# MAGIC Top 5 doctors by paid amount. The query has two wide operations (group by doctor, then sort by total).
# MAGIC Predict the stages with AQE off, then compare with AQE on.

# COMMAND ----------

top_doctors = (claims.groupBy("doctor_id")
               .agg(F.sum("paid_amount").alias("paid_inr"))
               .orderBy(F.desc("paid_inr")))

spark.conf.set("spark.sql.adaptive.enabled", "false")
count_jobs("top doctors written, AQE off", lambda: top_doctors.write.mode("overwrite")
           .parquet(f"{WORK}/ch06/top_doctors_noaqe"))
spark.conf.set("spark.sql.adaptive.enabled", "true")
count_jobs("top doctors written, AQE on", lambda: top_doctors.write.mode("overwrite")
           .parquet(f"{WORK}/ch06/top_doctors"))

# COMMAND ----------

count_jobs("top 5 doctors collect()", lambda: top_doctors.limit(5).collect())
top_doctors.limit(5).explain()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.4: Actions that launch several jobs
# MAGIC Explain each extra job: schema inference, the broadcast of a small table, and the sampling job of a sort.

# COMMAND ----------

hospitals = spark.read.option("header", True).csv(f"{RAW}/reference/hospitals.csv")
by_hospital = (claims.join(hospitals, "hospital_id")
               .groupBy("hospital_name").agg(F.sum("paid_amount").alias("paid_inr")))
count_jobs("broadcast join + group by, collect()", lambda: by_hospital.collect())

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "false")
count_jobs("same DataFrame object, AQE now off", lambda: by_hospital.collect())
count_jobs("query rebuilt, AQE off", lambda: claims.join(hospitals, "hospital_id")
           .groupBy("hospital_name").agg(F.sum("paid_amount").alias("paid_inr")).collect())
count_jobs("sort all claim lines by paid, AQE off", lambda: claims.orderBy("paid_amount")
           .write.mode("overwrite").parquet(f"{WORK}/ch06/claims_sorted"))
spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.5: show() is not a full scan, until it has to be
# MAGIC An analyst runs `show()` on a filter that matches few or no rows and asks why it ran more than one job.

# COMMAND ----------

count_jobs("show() on a common filter", lambda: claims.filter(F.col("paid_amount") > 300000).show(3))
count_jobs("show() on a filter that matches nothing", lambda: claims.filter(F.col("paid_amount") > 400000).show(3))
print("spark.sql.limit.scaleUpFactor =", spark.conf.get("spark.sql.limit.scaleUpFactor"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.6: Shuffle write and shuffle read in numbers
# MAGIC Paid amount per doctor. Measure what the map stage wrote to shuffle files and what the reduce stage read.

# COMMAND ----------

per_doctor = claims.groupBy("doctor_id").agg(F.sum("paid_amount").alias("paid_inr"))
count_jobs("paid per doctor, collect()", lambda: per_doctor.collect())
sql_metrics(["number of output rows", "shuffle records written", "shuffle bytes written",
             "records read", "local bytes read", "number of partitions", "partition data size",
             "size of files read"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.7: Predict jobs, stages and tasks (exercise set)
# MAGIC Write down your prediction for each snippet before running the cell. Answers are in the chapter text.

# COMMAND ----------

encounters = spark.read.schema(
    "encounter_id STRING, patient_id LONG, hospital_id STRING, doctor_id STRING, dept_id STRING, "
    "encounter_type STRING, admit_ts TIMESTAMP, discharge_ts TIMESTAMP, diagnosis_code STRING, "
    "status STRING, admission_source STRING").option("header", True).csv(f"{RAW}/encounters/encounters.csv")

exercises = [
    ("E1 filter + count", lambda: claims.filter(F.col("claim_status") == "DENIED").count()),
    ("E2 select + write", lambda: claims.select("claim_id", "paid_amount").write.mode("overwrite")
        .parquet(f"{WORK}/ch06/e2")),
    ("E3 groupBy + collect", lambda: claims.groupBy("payer_id").count().collect()),
    ("E4 distinct + count", lambda: claims.select("patient_id").distinct().count()),
    ("E5 join encounters (big) + count", lambda: claims.join(encounters, "encounter_id").count()),
    ("E6 groupBy, then join back", lambda: claims.join(
        claims.groupBy("patient_id").agg(F.count("*").alias("n")), "patient_id").count()),
    ("E7 take(5)", lambda: claims.take(5)),
    ("E8 repartition(4) + groupBy + collect", lambda: claims.repartition(4).groupBy("hospital_id").count().collect()),
]

spark.conf.set("spark.sql.adaptive.enabled", "false")
spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")   # textbook picture: no broadcast, no AQE
for label, action in exercises:
    count_jobs(label + " [AQE off]", action)
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")

# COMMAND ----------

for label, action in exercises:
    count_jobs(label + " [AQE on]", action)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.8: Name your jobs so you can find them in the Spark UI
# MAGIC The nightly notebook runs twenty queries. Label each step so the Jobs and SQL / DataFrame tabs show
# MAGIC business names instead of `collect at <command-123>`.

# COMMAND ----------

sc.setJobDescription("ch06 step 3: paid per payer for finance")
claims.groupBy("payer_id").agg(F.sum("paid_amount")).collect()
sc.setJobDescription(None)
sql_metrics(["number of output rows"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.9: When a task fails
# MAGIC A Python function crashes on one bad value. Read the error message: which stage and task failed,
# MAGIC how many attempts were made, and why the whole job failed.

# COMMAND ----------

from pyspark.sql.types import DoubleType

@F.udf(DoubleType())
def strict_parse(s):
    return float(s)          # fails on "INR 1,234.50"

dec7 = spark.read.option("header", True).csv(f"{RAW}/claims_daily/ingest_date=2026-12-07")
try:
    dec7.select(strict_parse(F.col("billed_amt")).alias("amt")).collect()
except Exception as e:
    print(type(e).__name__, "|", str(e).strip().splitlines()[-1])
    jvm_trace = getattr(e, "_stackTrace", "") or ""     # Java side of the error (classic compute)
    print(jvm_trace.splitlines()[0][:230] if jvm_trace else "(no JVM trace)")

# COMMAND ----------

print("spark.task.maxFailures =", sc.getConf().get("spark.task.maxFailures", "4 (default; local mode uses 1)"))
print("spark.speculation      =", sc.getConf().get("spark.speculation", "false (default)"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 6.10: Watch parallelism: slots and waves
# MAGIC With 2 cores, a stage of 12 tasks runs in waves. Time a CPU-heavy stage at 2, 4 and 12 partitions.

# COMMAND ----------

def hash_rows(df):
    return df.select(F.sha2(F.concat_ws("|", *df.columns), 256).alias("h"))

for n in (1, 2, 4, 12):
    count_jobs(f"repartition({n}) then sha2 of every row",
               lambda: hash_rows(claims.repartition(n)).write.mode("overwrite").format("noop").save())
