# Databricks notebook source
# MAGIC %md
# MAGIC # Chapter 7: The Catalyst optimizer
# MAGIC Problem statements 7.1 to 7.10. Run `00_setup` first (the next cell does it).
# MAGIC `explain()` works on every access mode. The rule-metrics and SQL-metrics helpers use internal JVM objects
# MAGIC and need classic compute (`hc-pyspark-lab`, Dedicated access mode).

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

import io, re, contextlib
from pyspark.sql import functions as F

dbutils.fs.rm(f"{WORK}/ch07", True)

def plan_text(df, mode="simple"):
    """Return what df.explain(mode) prints, as a string."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()

def section(df, title, mode="extended"):
    """Print one section of the extended plan, for example 'Optimized Logical Plan'."""
    parts = re.split(r"^== (.+) ==$", plan_text(df, mode), flags=re.M)
    for name, body in zip(parts[1::2], parts[2::2]):
        if name == title:
            print(f"== {name} ==" + body.rstrip())

claims = spark.read.parquet(f"{RAW}/claims")
hospitals = (spark.read.option("header", True)
             .schema("hospital_id STRING, hospital_name STRING, city STRING, state STRING, beds INT, opened_date DATE")
             .csv(f"{RAW}/reference/hospitals.csv"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.1: Your first physical plan
# MAGIC The denials team wants denied claim lines above INR 50,000 with claim id, hospital and billed amount.
# MAGIC Print the physical plan and find what Spark will read and which filters it hands to the Parquet reader.

# COMMAND ----------

denied_big = (claims
              .filter((F.col("claim_status") == "DENIED") & (F.col("billed_amount") > 50000))
              .select("claim_id", "hospital_id", "billed_amount"))
denied_big.explain()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.2: The four plans of one query
# MAGIC Denied lines at the Kadapa hospital, with the hospital name. The filter is written after the join.
# MAGIC Print the parsed, analyzed, optimized and physical plans and follow the filter as Catalyst moves it.

# COMMAND ----------

kadapa_denied = (claims.join(hospitals, "hospital_id")
                 .filter((F.col("city") == "Kadapa") & (F.col("claim_status") == "DENIED"))
                 .select("claim_id", "hospital_name", "paid_amount"))
kadapa_denied.explain(mode="extended")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.3: Which optimizer rules fired?
# MAGIC Count the rule applications Catalyst made for a deliberately clumsy query: constant arithmetic,
# MAGIC a `lit(True)` in a condition, two filters in a row and a projection on top of a projection.

# COMMAND ----------

RuleExecutor = spark._jvm.org.apache.spark.sql.catalyst.rules.RuleExecutor   # internal, classic compute only
RuleExecutor.resetMetrics()

clumsy = (claims
          .filter(F.lit(True) & (F.col("paid_amount") > F.lit(1000) * F.lit(10)))
          .filter(F.col("claim_status") == "PAID")
          .select("claim_id", "paid_amount", "submitted_ts")
          .select("claim_id", "paid_amount", (F.lit(30) * F.lit(24)).alias("sla_hours")))
section(clumsy, "Optimized Logical Plan")

# COMMAND ----------

fired = []
for line in RuleExecutor.dumpTimeSpent().splitlines():
    m = re.match(r"^(org\.apache\.spark\.\S+)\s+\d+ / \d+\s+(\d+) / (\d+)", line.strip())
    if m and int(m.group(2)) > 0 and ".optimizer." in m.group(1):
        fired.append((m.group(1).split(".")[-1], int(m.group(2)), int(m.group(3))))
print(f"{'optimizer rule':38} effective runs / total runs")
for name, eff, total in sorted(fired):
    print(f"{name:38} {eff} / {total}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.4: Column pruning
# MAGIC The payer report needs only three of the sixteen claims columns, but the code joins first and
# MAGIC selects at the very end. Check that Spark still reads only the columns it needs.

# COMMAND ----------

payers = spark.read.option("header", True).csv(f"{RAW}/reference/payers.csv")
payer_report = (claims.join(payers, "payer_id")
                .groupBy("payer_name")
                .agg(F.sum("paid_amount").alias("paid_inr")))
for line in plan_text(payer_report).splitlines():
    if "FileScan" in line:
        print(line.strip().split("FileScan ")[1][:60], "...", line[line.index("ReadSchema"):])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.5: Sargable or not? Filters the reader can use
# MAGIC Two developers filter 2026 claims, one with `year(service_date) == 2026`, one with a date range.
# MAGIC Compare what reaches the Parquet reader (PushedFilters) and explain the difference.

# COMMAND ----------

by_year = claims.filter(F.year("service_date") == 2026).select("claim_id")
by_range = claims.filter((F.col("service_date") >= "2026-01-01") & (F.col("service_date") < "2027-01-01")).select("claim_id")
for name, df in (("year() == 2026", by_year), ("date range", by_range)):
    scan = next(l for l in plan_text(df).splitlines() if "FileScan" in l)
    print(f"{name:15} PushedFilters: {scan[scan.index('PushedFilters: ') + 15:scan.index(', ReadSchema')]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.6: Partition pruning and dynamic partition pruning
# MAGIC Write claims partitioned by hospital, then (a) filter one hospital directly and (b) filter hospitals by city
# MAGIC through a join. Find PartitionFilters and the dynamic pruning expression, and count the files read.

# COMMAND ----------

(claims.write.mode("overwrite").partitionBy("hospital_id")
 .parquet(f"{WORK}/ch07/claims_by_hospital"))
claims_part = spark.read.parquet(f"{WORK}/ch07/claims_by_hospital")

direct = claims_part.filter(F.col("hospital_id") == "KDP01").agg(F.sum("paid_amount").alias("paid_inr"))
scan = next(l for l in plan_text(direct).splitlines() if "FileScan" in l)
print("direct filter  ->", scan[scan.index("PartitionFilters"):scan.index(", PushedFilters")])

# COMMAND ----------

via_join = (claims_part.join(hospitals.filter(F.col("city") == "Kadapa"), "hospital_id")
            .groupBy("hospital_name").agg(F.sum("paid_amount").alias("paid_inr")))
scan = next(l for l in plan_text(via_join).splitlines() if "FileScan parquet" in l)
print("through a join ->", scan[scan.index("PartitionFilters"):scan.index(", PushedFilters")])
display(via_join)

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

via_join.collect()
sql_metrics(["number of files read", "number of partitions read", "static number of files read",
             "dynamic partition pruning time", "number of output rows"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.7: Read EXPLAIN FORMATTED like a senior engineer
# MAGIC Paid amount per hospital name for 2026 PAID lines. Print the formatted plan and walk it bottom-up.

# COMMAND ----------

hospital_paid = (claims
    .filter((F.col("claim_status") == "PAID") & (F.col("service_date") >= "2026-01-01"))
    .join(hospitals, "hospital_id")
    .groupBy("hospital_name")
    .agg(F.sum("paid_amount").alias("paid_inr")))
hospital_paid.explain(mode="formatted")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.8: Statistics and the cost-based optimizer
# MAGIC Save claims and hospitals as tables, look at the size estimates Catalyst uses (`explain("cost")`),
# MAGIC then collect column statistics with ANALYZE TABLE and compare the estimates.

# COMMAND ----------

# Parquet tables here because open-source Delta does not support ANALYZE TABLE; on Databricks use Delta tables.
claims.write.mode("overwrite").format("parquet").saveAsTable(tname("ch07_claims_pq"))
hospitals.write.mode("overwrite").format("parquet").saveAsTable(tname("ch07_hospitals_pq"))

def cost_query():
    return (spark.table(tname("ch07_claims_pq")).filter(F.col("claim_status") == "PAID")
            .join(spark.table(tname("ch07_hospitals_pq")), "hospital_id"))

section(cost_query(), "Optimized Logical Plan", mode="cost")

# COMMAND ----------

# MAGIC %sql
# MAGIC ANALYZE TABLE hc_dev.pyspark_lab.ch07_claims_pq COMPUTE STATISTICS FOR COLUMNS claim_status, hospital_id;
# MAGIC ANALYZE TABLE hc_dev.pyspark_lab.ch07_hospitals_pq COMPUTE STATISTICS FOR ALL COLUMNS;

# COMMAND ----------

spark.conf.set("spark.sql.cbo.enabled", "true")   # open-source default false; check your runtime's value
section(cost_query(), "Optimized Logical Plan", mode="cost")

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE EXTENDED hc_dev.pyspark_lab.ch07_claims_pq claim_status

# COMMAND ----------

# Databricks-only: ANALYZE on a Unity Catalog Delta table (predictive optimization can also collect stats)
claims.write.mode("overwrite").saveAsTable(tname("ch07_claims"))
spark.sql(f"ANALYZE TABLE {tname('ch07_claims')} COMPUTE STATISTICS FOR ALL COLUMNS")
display(spark.sql(f"DESCRIBE EXTENDED {tname('ch07_claims')} claim_status"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.9: Why a Python UDF blinds Catalyst
# MAGIC The same "high value" filter written as a Python UDF and as a built-in expression.
# MAGIC Compare PushedFilters and find the BatchEvalPython / ArrowEvalPython operator.

# COMMAND ----------

from pyspark.sql.types import BooleanType

@F.udf(BooleanType())
def is_high_value(amount):
    return amount is not None and float(amount) > 100000

udf_filter = claims.filter(is_high_value("paid_amount")).select("claim_id", "paid_amount")
builtin_filter = claims.filter(F.col("paid_amount") > 100000).select("claim_id", "paid_amount")
print(plan_text(udf_filter))
scan = next(l for l in plan_text(builtin_filter).splitlines() if "FileScan" in l)
print("built-in version PushedFilters:", scan[scan.index("PushedFilters: ") + 15:scan.index(", ReadSchema")])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 7.10: DataFrame API and SQL get the same plan
# MAGIC Write the Kadapa denied-lines query in Spark SQL and prove that Catalyst produces the same optimized plan.

# COMMAND ----------

claims.createOrReplaceTempView("v_claims")
hospitals.createOrReplaceTempView("v_hospitals")
kadapa_sql = spark.sql("""
    SELECT c.claim_id, h.hospital_name, c.paid_amount
    FROM v_claims c JOIN v_hospitals h ON c.hospital_id = h.hospital_id
    WHERE h.city = 'Kadapa' AND c.claim_status = 'DENIED'
""")

def normalized_optimized(df):
    txt = plan_text(df, "extended")
    body = txt.split("== Optimized Logical Plan ==")[1].split("== Physical Plan ==")[0]
    return re.sub(r"#\d+L?", "", body).strip()        # drop expression ids such as #14

print("same optimized plan:", normalized_optimized(kadapa_sql) == normalized_optimized(kadapa_denied))
print(normalized_optimized(kadapa_sql))
