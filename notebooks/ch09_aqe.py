# Databricks notebook source
# MAGIC %md
# MAGIC # Chapter 9: Adaptive Query Execution (AQE)
# MAGIC Problem statements 9.1 to 9.9. Run `00_setup` first (the next cell does it).
# MAGIC The sample data is small, so some cells lower AQE thresholds to make the effects visible; each cell
# MAGIC restores the defaults afterwards. Job/task counters and SQL metrics need classic compute (`hc-pyspark-lab`).

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import io, re, time, contextlib
from pyspark.sql import functions as F

dbutils.fs.rm(f"{WORK}/ch09", True)

sc = spark.sparkContext                 # classic compute only
tracker = sc.statusTracker()
_group_no = [0]

def count_jobs(label, action):
    """Run action() in its own job group and print the jobs, stages and tasks it launched."""
    _group_no[0] += 1
    group = f"ch09-{_group_no[0]}"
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

def _seq(s):
    return [s.apply(i) for i in range(s.size())]

def sql_metrics(names=None, nodes=None):
    """Print the SQL / DataFrame tab metrics of the last query (internal API, classic compute only)."""
    store = spark._jsparkSession.sharedState().statusStore()
    last = _seq(store.executionsList())[-1]
    values = store.executionMetrics(last.executionId())
    for node in _seq(store.planGraph(last.executionId()).allNodes()):
        if nodes and not any(node.name().startswith(n) for n in nodes):
            continue
        shown = []
        for m in _seq(node.metrics()):
            v = values.get(m.accumulatorId())
            if v.isDefined() and (names is None or m.name() in names):
                shown.append(f"{m.name()}: {v.get()}".replace("\n", " "))
        if shown:
            print(f"  {node.name()}")
            for s in shown:
                print(f"      {s}")

def last_plan():
    """Final physical plan of the last query, as the SQL / DataFrame tab shows it (internal API)."""
    store = spark._jsparkSession.sharedState().statusStore()
    return _seq(store.executionsList())[-1].physicalPlanDescription()

def conf(key):
    try:
        return spark.conf.get(key)
    except Exception:
        return "(not set: falls back to its parent setting)"

def plan_text(df, mode="simple"):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()

claims = spark.read.parquet(f"{RAW}/claims")
hospitals = spark.read.option("header", True).csv(f"{RAW}/reference/hospitals.csv")
payers = spark.read.option("header", True).csv(f"{RAW}/reference/payers.csv")
encounters = spark.read.schema(
    "encounter_id STRING, patient_id LONG, hospital_id STRING, doctor_id STRING, dept_id STRING, "
    "encounter_type STRING, admit_ts TIMESTAMP, discharge_ts TIMESTAMP, diagnosis_code STRING, "
    "status STRING, admission_source STRING").option("header", True).csv(f"{RAW}/encounters/encounters.csv")

for k in ["spark.sql.adaptive.enabled", "spark.sql.adaptive.coalescePartitions.enabled",
          "spark.sql.adaptive.advisoryPartitionSizeInBytes", "spark.sql.adaptive.coalescePartitions.parallelismFirst",
          "spark.sql.adaptive.skewJoin.enabled", "spark.sql.adaptive.skewJoin.skewedPartitionFactor",
          "spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes", "spark.sql.autoBroadcastJoinThreshold",
          "spark.sql.adaptive.autoBroadcastJoinThreshold", "spark.sql.adaptive.localShuffleReader.enabled"]:
    print(f"{k:58} {conf(k)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.1: Initial plan, final plan
# MAGIC Lines and paid amount per hospital. Print the plan before the query runs and after it has run,
# MAGIC and find what changed.

# COMMAND ----------

per_hospital = claims.groupBy("hospital_id").agg(F.count("*").alias("lines"), F.sum("paid_amount").alias("paid_inr"))
per_hospital.explain()

# COMMAND ----------

display(per_hospital.orderBy(F.desc("lines")))
per_hospital.collect()
per_hospital.explain()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.2: Coalescing 200 shuffle partitions
# MAGIC Paid amount per doctor with the open-source default of 200 shuffle partitions. Count the reduce tasks
# MAGIC with AQE off and on, and read the AQEShuffleRead metrics.

# COMMAND ----------

spark.conf.set("spark.sql.shuffle.partitions", "200")
per_doctor = lambda: claims.groupBy("doctor_id").agg(F.sum("paid_amount").alias("paid_inr")).collect()

spark.conf.set("spark.sql.adaptive.enabled", "false")
count_jobs("per doctor, AQE off", per_doctor)
spark.conf.set("spark.sql.adaptive.enabled", "true")
count_jobs("per doctor, AQE on", per_doctor)
sql_metrics(["number of partitions", "partition data size", "number of coalesced partitions"], nodes=["AQEShuffleRead", "Exchange"])

# COMMAND ----------

per_lines = lambda: claims.groupBy("claim_id").agg(F.sum("paid_amount").alias("paid_inr")).write.mode("overwrite").format("noop").save()
for first in ("true", "false"):
    spark.conf.set("spark.sql.adaptive.coalescePartitions.parallelismFirst", first)
    count_jobs(f"per claim_id (~176k groups), parallelismFirst={first}", per_lines)
    sql_metrics(["number of partitions", "partition data size"], nodes=["AQEShuffleRead"])
spark.conf.unset("spark.sql.adaptive.coalescePartitions.parallelismFirst")
spark.conf.set("spark.sql.shuffle.partitions", "8")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.3: Sort-merge join turned into a broadcast join at runtime
# MAGIC Claim lines for 2026 inpatient encounters of the busy doctor P00007. The encounters file (11 MB) is
# MAGIC above the 10 MB broadcast threshold, so the plan starts as a sort-merge join; after the filter only a
# MAGIC few hundred encounters remain.

# COMMAND ----------

spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "1MB")            # static limit (scaled down)
spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "10MB")  # runtime limit (Databricks: 30 MB)
p7 = encounters.filter((F.col("doctor_id") == "P00007") & (F.col("encounter_type") == "INPATIENT")
                       & (F.col("admit_ts") >= "2026-01-01"))
p7_claims = claims.join(p7.select("encounter_id", "admit_ts"), "encounter_id")
print([l.strip()[:60] for l in plan_text(p7_claims).splitlines() if "Join" in l])

# COMMAND ----------

count_jobs("P00007 2026 inpatient claim lines, count()", lambda: p7_claims.count())
final = last_plan()
print("\n".join(l[:105] for l in final.split("== Initial Plan ==")[0].splitlines() if l.strip()))

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "false")
q = claims.join(p7.select("encounter_id", "admit_ts"), "encounter_id")
count_jobs("same join, AQE off", lambda: q.count())
print([l.strip()[:40] for l in plan_text(q).splitlines() if "Join" in l])
spark.conf.set("spark.sql.adaptive.enabled", "true")
spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")
spark.conf.unset("spark.sql.adaptive.autoBroadcastJoinThreshold")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.4: Skew join on payer PY04 and hospital HYD01
# MAGIC Enrich every claim line with payer details when the payer table cannot be broadcast (we switch broadcast
# MAGIC off to imitate a big dimension). PY04 holds about 45% of the lines. Compare task sizes with AQE skew
# MAGIC handling off and on.

# COMMAND ----------

display(claims.groupBy("payer_id").count().withColumn("share_pct", F.round(F.col("count") * 100 / claims.count(), 1))
        .orderBy(F.desc("count")).limit(3))

# COMMAND ----------

spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")            # imitate a dimension too big to broadcast
spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "1MB")              # small data: scale the
spark.conf.set("spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes", "1MB")  # thresholds down

def payer_join():
    return claims.join(payers, "payer_id")

spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "false")
count_jobs("claims x payers, skew join OFF", lambda: payer_join().write.mode("overwrite").format("noop").save())
sql_metrics(["number of partitions", "partition data size", "number of skewed partitions",
             "number of skewed partition splits"], nodes=["AQEShuffleRead"])
sql_metrics(["duration"], nodes=["WholeStageCodegen (3)"])

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
count_jobs("claims x payers, skew join ON", lambda: payer_join().write.mode("overwrite").format("noop").save())
sql_metrics(["number of partitions", "partition data size", "number of skewed partitions",
             "number of skewed partition splits"], nodes=["AQEShuffleRead"])
sql_metrics(["duration"], nodes=["WholeStageCodegen (3)"])

# COMMAND ----------

payer_join().write.mode("overwrite").format("noop").save()
print("\n".join(l[:100] for l in last_plan().split("== Initial Plan ==")[0].splitlines() if l.strip()))

# COMMAND ----------

hyd = claims.join(hospitals, "hospital_id")
count_jobs("claims x hospitals (HYD01 55%), skew join ON", lambda: hyd.write.mode("overwrite").format("noop").save())
sql_metrics(["number of partitions", "partition data size", "number of skewed partitions",
             "number of skewed partition splits"], nodes=["AQEShuffleRead"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.5: Join types AQE can and cannot de-skew
# MAGIC Run the payer join as left, right and full outer joins and check whether the skew split happened.

# COMMAND ----------

for how in ("inner", "left", "right", "full"):
    claims.join(payers, "payer_id", how).write.mode("overwrite").format("noop").save()
    final = last_plan().split("== Initial Plan ==")[0]
    print(f"{how:6} join -> skew split used: {'skew=true' in final}")

spark.conf.unset("spark.sql.autoBroadcastJoinThreshold")
spark.conf.unset("spark.sql.adaptive.autoBroadcastJoinThreshold")
spark.conf.unset("spark.sql.adaptive.advisoryPartitionSizeInBytes")
spark.conf.unset("spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.6: Empty relation propagation
# MAGIC A report joins claims to TELEHEALTH encounters, a type Meridian does not record yet. Show that AQE
# MAGIC notices the empty side at runtime and skips the rest of the work.

# COMMAND ----------

tele = encounters.filter(F.col("encounter_type") == "TELEHEALTH").select("encounter_id", "encounter_type")
tele_claims = claims.join(tele, "encounter_id").groupBy("hospital_id").agg(F.sum("paid_amount").alias("paid_inr"))
count_jobs("claims x TELEHEALTH encounters", lambda: tele_claims.collect())
print("\n".join(l[:100] for l in plan_text(tele_claims).split("== Initial Plan ==")[0].splitlines() if l.strip()))

# COMMAND ----------

static_empty = claims.filter(F.lit(False)).join(hospitals, "hospital_id")
print(plan_text(static_empty))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.7: What AQE cannot fix: a skewed window
# MAGIC Rank every claim line by paid amount within its hospital. All HYD01 rows must meet in one task; AQE
# MAGIC cannot split a window partition. Measure the task sizes.

# COMMAND ----------

from pyspark.sql import Window

spark.conf.set("spark.sql.shuffle.partitions", "6")
ranked = claims.withColumn("rank_in_hospital",
                           F.rank().over(Window.partitionBy("hospital_id").orderBy(F.desc("paid_amount"))))
count_jobs("rank per hospital", lambda: ranked.write.mode("overwrite").format("noop").save())
sql_metrics(["partition data size", "number of partitions"], nodes=["AQEShuffleRead"])
display(claims.groupBy(F.expr("pmod(hash(hospital_id), 6)").alias("shuffle_partition"))
        .agg(F.count("*").alias("rows"), F.collect_set("hospital_id").alias("hospitals")).orderBy("shuffle_partition"))
spark.conf.set("spark.sql.shuffle.partitions", "8")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.8: REBALANCE before a write
# MAGIC Write claims partitioned by hospital. `repartition("hospital_id")` puts all HYD01 rows in one task and one
# MAGIC big file; the REBALANCE hint lets AQE split it. Count files per hospital folder.

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "2MB")

def files_per_hospital(path):
    return {f.name.rstrip("/"): len([x for x in dbutils.fs.ls(f.path) if x.name.endswith(".parquet")])
            for f in dbutils.fs.ls(path) if f.name.startswith("hospital_id=")}

claims.repartition("hospital_id").write.mode("overwrite").partitionBy("hospital_id").parquet(f"{WORK}/ch09/by_repartition")
claims.hint("rebalance", "hospital_id").write.mode("overwrite").partitionBy("hospital_id").parquet(f"{WORK}/ch09/by_rebalance")
print("repartition :", files_per_hospital(f"{WORK}/ch09/by_repartition"))
print("rebalance   :", files_per_hospital(f"{WORK}/ch09/by_rebalance"))
spark.conf.unset("spark.sql.adaptive.advisoryPartitionSizeInBytes")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 9.9: AQE settings on Databricks
# MAGIC Read the Databricks names and set auto-optimized shuffle for a session.

# COMMAND ----------

# Databricks-only: spark.databricks.* configuration names and shuffle partitions "auto"
for k in ["spark.databricks.optimizer.adaptive.enabled", "spark.databricks.adaptive.autoBroadcastJoinThreshold",
          "spark.databricks.adaptive.emptyRelationPropagation.enabled", "spark.sql.shuffle.partitions"]:
    print(f"{k:58} {conf(k)}")
spark.conf.set("spark.sql.shuffle.partitions", "auto")
