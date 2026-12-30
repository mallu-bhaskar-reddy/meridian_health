# Databricks notebook source
# MAGIC %md
# MAGIC # Chapter 8: The Tungsten execution engine
# MAGIC Problem statements 8.1 to 8.9. Run `00_setup` first (the next cell does it).
# MAGIC Use `hc-pyspark-lab` with Photon OFF for problems 8.1 to 8.8 so you see the classic Tungsten operators;
# MAGIC problem 8.9 needs a Photon-enabled cluster. Timings are for comparing variants only.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import io, re, time, contextlib
from pyspark.sql import functions as F

dbutils.fs.rm(f"{WORK}/ch08", True)
sc = spark.sparkContext            # classic compute only (used in 8.7)

def plan_text(df, mode="simple"):
    """Return what df.explain(mode) prints, as a string."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()

def timed(label, action, repeat=3):
    """Run action() several times and print the best wall-clock time (local timings: compare only)."""
    best = None
    for _ in range(repeat):
        t0 = time.time()
        action()
        secs = time.time() - t0
        best = secs if best is None else min(best, secs)
    print(f"{label:42} best of {repeat}: {best:6.2f} s")
    return best

claims = spark.read.parquet(f"{RAW}/claims")
hospitals = spark.read.option("header", True).csv(f"{RAW}/reference/hospitals.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.1: Find the code-generated stages in a plan
# MAGIC For the 2026 paid-per-hospital query, mark which operators Spark fuses into generated Java code
# MAGIC and which ones stand alone.

# COMMAND ----------

hospital_paid = (claims
    .filter((F.col("claim_status") == "PAID") & (F.col("service_date") >= "2026-01-01"))
    .join(hospitals, "hospital_id")
    .groupBy("hospital_name")
    .agg(F.sum("paid_amount").alias("paid_inr")))
hospital_paid.collect()          # run it, so the plan below is the final adaptive plan
for line in plan_text(hospital_paid).splitlines():
    if "Initial Plan" in line:
        break
    print(line[:118])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.2: Look at the generated code
# MAGIC Print how many whole-stage codegen subtrees the simple paid-claims filter has, and the core of the
# MAGIC generated loop.

# COMMAND ----------

paid_big = claims.filter((F.col("claim_status") == "PAID") & (F.col("paid_amount") > 100000)).select("claim_id", "paid_amount")
code = plan_text(paid_big, "codegen")
print(code.splitlines()[0])
lines = code.splitlines()
start = next(i for i, l in enumerate(lines) if "protected void processNext()" in l)
print("\n".join(l.rstrip() for l in lines[start:start + 22]))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.3: What whole-stage codegen is worth
# MAGIC Run a CPU-heavy aggregation (four million rows of arithmetic) with whole-stage codegen on and off,
# MAGIC and compare plans and times.

# COMMAND ----------

copies = spark.range(8).withColumnRenamed("id", "copy_no")
big = claims.select("hospital_id", "paid_amount", "billed_amount").crossJoin(F.broadcast(copies))   # about 4 million rows

def heavy_agg():
    return (big.withColumn("net", (F.col("billed_amount") - F.coalesce("paid_amount", F.lit(0))) * (F.col("copy_no") + 1))
            .filter(F.col("net") > 0)
            .groupBy("hospital_id")
            .agg(F.sum("net").alias("net_inr"), F.max("billed_amount").alias("max_billed")))

def run_heavy():
    heavy_agg().write.mode("overwrite").format("noop").save()

print("rows:", big.count())
t_on = timed("whole-stage codegen ON", run_heavy)
spark.conf.set("spark.sql.codegen.wholeStage", "false")
t_off = timed("whole-stage codegen OFF", run_heavy)
print([l.strip()[:60] for l in plan_text(heavy_agg()).splitlines()[1:4]])
spark.conf.set("spark.sql.codegen.wholeStage", "true")
print(f"codegen OFF is {t_off / t_on:.1f}x slower (local run, 2 cores)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.4: The vectorized Parquet reader
# MAGIC Read four claims columns and aggregate them, with the vectorized (columnar batch) reader on and off.
# MAGIC Check `Batched` and `ColumnarToRow` in the plan.

# COMMAND ----------

def scan_agg():
    return (spark.read.parquet(f"{RAW}/claims")
            .groupBy("hospital_id", "claim_status")
            .agg(F.sum("paid_amount"), F.sum("billed_amount")))

for setting in ("true", "false"):
    spark.conf.set("spark.sql.parquet.enableVectorizedReader", setting)
    df = scan_agg()
    df.collect()                                   # run it, then read the final plan
    p = plan_text(df)
    print(f"vectorized={setting:5}  Batched: {'true' if 'Batched: true' in p else 'false':5}  "
          f"ColumnarToRow in plan: {'ColumnarToRow' in p}")
    timed(f"scan + aggregate, vectorized={setting}", lambda: scan_agg().write.mode("overwrite").format("noop").save())
spark.conf.set("spark.sql.parquet.enableVectorizedReader", "true")
print("batch size:", spark.conf.get("spark.sql.parquet.columnarReaderBatchSize"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.5: A Python UDF breaks the fused pipeline
# MAGIC Add a Python UDF and a pandas UDF to the paid-claims query and see how the codegen stages split
# MAGIC around `BatchEvalPython` and `ArrowEvalPython`.

# COMMAND ----------

import pandas as pd
from pyspark.sql.types import DoubleType

@F.udf(DoubleType())
def gst_py(amount):
    return None if amount is None else float(amount) * 1.18

@F.pandas_udf(DoubleType())
def gst_pd(amount: pd.Series) -> pd.Series:
    return amount.astype("float64") * 1.18

for name, fn in (("Python UDF", gst_py), ("pandas UDF", gst_pd)):
    df = claims.filter(F.col("claim_status") == "PAID").select("claim_id", fn("paid_amount").alias("with_gst"))
    print(f"--- {name}")
    print("\n".join(l[:110] for l in plan_text(df).splitlines()[1:6]))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.6: Which aggregation algorithm did Tungsten pick?
# MAGIC Four aggregates over claims per hospital. Find HashAggregate, ObjectHashAggregate and SortAggregate
# MAGIC in the plans and explain why each was chosen.

# COMMAND ----------

aggs = {
    "sum(paid_amount)":            F.sum("paid_amount"),
    "max(claim_status) (string)":  F.max("claim_status"),
    "collect_set(payer_id)":       F.collect_set("payer_id"),
    "percentile_approx(paid)":     F.percentile_approx("paid_amount", 0.5),
}
for name, agg in aggs.items():
    p = plan_text(claims.groupBy("hospital_id").agg(agg))
    ops = sorted(set(re.findall(r"(HashAggregate|ObjectHashAggregate|SortAggregate)\(", p)))
    print(f"{name:30} -> {', '.join(ops)}")

# COMMAND ----------

spark.conf.set("spark.sql.execution.useObjectHashAggregateExec", "false")
p = plan_text(claims.groupBy("hospital_id").agg(F.collect_set("payer_id")))
print("collect_set with ObjectHashAggregate disabled ->", sorted(set(re.findall(r"(\w*Aggregate)\(", p))))
spark.conf.set("spark.sql.execution.useObjectHashAggregateExec", "true")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.7: Tungsten memory: how big is the cached claims table?
# MAGIC Cache claims, materialize it, and compare the in-memory size of Spark's compressed columnar cache
# MAGIC with the Parquet files on disk. Then print the memory settings that govern it.

# COMMAND ----------

claims_cached = spark.read.parquet(f"{RAW}/claims").cache()
claims_cached.count()                                   # cache is lazy: an action fills it
for info in sc._jsc.sc().getRDDStorageInfo():           # internal API, classic compute only
    print(f"cached: {info.name()[:60]}...")
    print(f"  partitions cached {info.numCachedPartitions()}/{info.numPartitions()}, "
          f"memory {info.memSize() / 1024 / 1024:.1f} MiB, disk {info.diskSize() / 1024 / 1024:.1f} MiB")
print("Parquet files on disk:", round(sum(f.size for f in dbutils.fs.ls(f"{RAW}/claims")) / 1024 / 1024, 1), "MiB")
print("storage level:", claims_cached.storageLevel)
print([l.strip()[:70] for l in plan_text(claims_cached.groupBy("hospital_id").count()).splitlines() if "InMemory" in l][:2])
claims_cached.unpersist()

# COMMAND ----------

conf = sc.getConf()
for key, default in [("spark.executor.memory", "1g"), ("spark.memory.fraction", "0.6"),
                     ("spark.memory.storageFraction", "0.5"), ("spark.memory.offHeap.enabled", "false"),
                     ("spark.memory.offHeap.size", "0")]:
    print(f"{key:30} {conf.get(key, default + ' (default)')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.8: DataFrame vs RDD vs Python UDF vs pandas UDF
# MAGIC Finance wants net amount (billed minus paid) per hospital. Write it four ways and time them on the same data.

# COMMAND ----------

from operator import add

@F.udf(DoubleType())
def net_py(billed, paid):
    return float(billed) - (float(paid) if paid is not None else 0.0)

@F.pandas_udf(DoubleType())
def net_pd(billed: pd.Series, paid: pd.Series) -> pd.Series:
    return billed.astype("float64") - paid.astype("float64").fillna(0.0)

base = claims.select("hospital_id", "billed_amount", "paid_amount")
variants = {
    "1 DataFrame built-ins": lambda: base.groupBy("hospital_id").agg(
        F.sum(F.col("billed_amount") - F.coalesce("paid_amount", F.lit(0)))).collect(),
    "2 RDD with Python lambdas": lambda: base.rdd.map(
        lambda r: (r.hospital_id, float(r.billed_amount) - float(r.paid_amount or 0))).reduceByKey(add).collect(),
    "3 Python UDF + groupBy": lambda: base.groupBy("hospital_id").agg(
        F.sum(net_py("billed_amount", "paid_amount"))).collect(),
    "4 pandas UDF + groupBy": lambda: base.groupBy("hospital_id").agg(
        F.sum(net_pd("billed_amount", "paid_amount"))).collect(),
}
results = {name: timed(name, fn) for name, fn in variants.items()}
fastest = min(results.values())
for name, secs in results.items():
    print(f"{name:28} {secs / fastest:5.1f}x the built-in time")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 8.9: Is my query running in Photon? (Databricks)
# MAGIC On a Photon-enabled cluster, check the plan for Photon operators and find the part that falls back.

# COMMAND ----------

# Databricks-only: Photon operators appear only on Photon-enabled compute
p_builtin = plan_text(hospital_paid)
p_udf = plan_text(claims.select("hospital_id", gst_py("paid_amount").alias("g")).groupBy("hospital_id").sum("g"))
print("built-in query uses Photon:", "Photon" in p_builtin)
print([l.strip()[:70] for l in p_udf.splitlines() if "Photon" in l or "EvalPython" in l][:6])
