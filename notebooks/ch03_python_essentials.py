# Databricks notebook source
# MAGIC %md
# MAGIC # Chapter 3: Python essentials for PySpark developers
# MAGIC Problem statements 3.1 to 3.17. Run `00_setup` first (the next cell does it).
# MAGIC Plain Python runs on the driver; each problem then shows where the same idea appears in PySpark.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

from pyspark.sql import functions as F
claims = spark.read.parquet(f"{RAW}/claims")
hospitals = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/reference/hospitals.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.1: Values, types and f-strings for a claim summary line
# MAGIC Print one readable summary line for a claim: id, hospital, billed amount with thousands separators and two decimals, and whether it is paid. Then see why money must not be a float.

# COMMAND ----------

claim_id = "C000000063"      # str
line_no = 1                  # int
billed = 556.39              # float
is_paid = True               # bool
paid_amount = None           # NoneType: Python's null

print(type(claim_id), type(line_no), type(billed), type(is_paid), type(paid_amount))
print(f"Claim {claim_id} line {line_no}: billed INR {billed:,.2f} | paid? {is_paid} | paid_amount={paid_amount}")
print(f"{'HYD01':<6}|{274824:>9,}|{55.0912:>6.1f}%")

# COMMAND ----------

from decimal import Decimal

print("float :", 0.1 + 0.2, "==", 0.3, "->", 0.1 + 0.2 == 0.3)
print("Decimal:", Decimal("0.1") + Decimal("0.2"), "==", Decimal("0.3"), "->", Decimal("0.1") + Decimal("0.2") == Decimal("0.3"))

row = claims.select("billed_amount").first()
print("Spark DECIMAL(12,2) arrives in Python as:", type(row.billed_amount).__name__, row.billed_amount)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.2: Lists and tuples: the hospital list and Row unpacking
# MAGIC Keep the six hospital ids in a list, slice and sort it, and unpack a tuple. Then see that a Spark `Row` behaves like a named tuple.

# COMMAND ----------

hospital_ids = ["HYD01", "KDP01", "CHN01", "BLR01", "VJA01", "PUN01"]   # list: ordered, changeable
print(len(hospital_ids), hospital_ids[0], hospital_ids[-1], hospital_ids[1:3])
print(sorted(hospital_ids), "HYD01" in hospital_ids)

hospital_ids.append("XYZ99")
hospital_ids.remove("XYZ99")

flagship = ("HYD01", "Meridian Hyderabad", 820)   # tuple: ordered, fixed
code, name, beds = flagship                       # unpacking
print(code, name, beds)

# COMMAND ----------

first = hospitals.select("hospital_id", "hospital_name", "beds").first()   # a Row
print(first)
print(first.hospital_id, first["beds"], first[1])
hid, hname, hbeds = first                                                  # unpack like a tuple
print(hid, hname, hbeds, first.asDict())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.3: Dictionaries: a rename map and a config
# MAGIC The source team sends a rename map from old column names to new names. Apply it with a dict, and keep pipeline settings in a config dict.

# COMMAND ----------

rename_map = {"billed_amount": "billed_inr", "paid_amount": "paid_inr", "claim_status": "status"}
print(rename_map["paid_amount"], rename_map.get("missing_col", "not mapped"))

for old, new in rename_map.items():
    print(f"{old} -> {new}")

renamed = claims.withColumnsRenamed(rename_map)      # PySpark takes the dict directly (Spark 3.4+)
print(renamed.columns)

# COMMAND ----------

config = {
    "source": f"{RAW}/claims",
    "target_table": tname("ch03_paid_claims"),
    "statuses": ["PAID", "PARTIAL"],
    "min_billed": 1000,
}
paid = (spark.read.parquet(config["source"])
        .filter(F.col("claim_status").isin(config["statuses"]))
        .filter(F.col("billed_amount") >= config["min_billed"]))
print(paid.count(), "lines meet the config")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.4: Sets: which hospital ids in the claims are not in the reference table?
# MAGIC Data quality wants every `hospital_id` in claims to exist in `reference/hospitals.csv`. Compare the two sets of ids.

# COMMAND ----------

ref_ids = {r.hospital_id for r in hospitals.select("hospital_id").collect()}          # small: safe to collect
claim_ids = {r.hospital_id for r in claims.select("hospital_id").distinct().collect()}  # distinct first: small

print("in claims, not in reference:", claim_ids - ref_ids)
print("in reference, no claims    :", ref_ids - claim_ids)
print("in both                    :", sorted(claim_ids & ref_ids))

# COMMAND ----------

orphans = claims.join(hospitals, "hospital_id", "left_anti")   # the Spark way for big data
print("orphan claim lines:", orphans.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.5: Comprehensions build column lists
# MAGIC Standardise all column names of the reference doctors file to upper case, keep only string columns, and fill empty values per column with a dict.

# COMMAND ----------

amounts = [556.39, 1200.0, 45264.84, 80.5]
big = [a for a in amounts if a > 1000]
rounded = {i: round(a) for i, a in enumerate(amounts)}
print(big, rounded)

doctors = spark.read.option("header", True).option("inferSchema", True).csv(f"{RAW}/reference/doctors.csv")
upper_cols = doctors.select([F.col(c).alias(c.upper()) for c in doctors.columns])
print(upper_cols.columns)

string_cols = [f.name for f in doctors.schema.fields if f.dataType.simpleString() == "string"]
print("string columns:", string_cols)
filled = doctors.fillna({c: "UNKNOWN" for c in string_cols})
print(filled.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.6: Functions with default, *args and **kwargs: a reusable audit step
# MAGIC Every silver table needs a load timestamp and a source label, and sometimes extra literal columns. Write one function that adds them.

# COMMAND ----------

def add_audit_columns(df, source="unknown", *drop_cols, **extra_literals):
    """Add load_ts and source columns, drop listed columns, add extra literal columns."""
    out = df.withColumn("load_ts", F.current_timestamp()).withColumn("source", F.lit(source))
    if drop_cols:
        out = out.drop(*drop_cols)                 # *drop_cols unpacks the tuple into arguments
    for name, value in extra_literals.items():
        out = out.withColumn(name, F.lit(value))
    return out

audited = add_audit_columns(hospitals, "reference_csv", "opened_date", "state", env="dev", version=1)
audited.printSchema()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.7: Lambdas, map, filter and reduce in plain Python and in Spark
# MAGIC Sum the billed amounts above 1,000 from a small Python list, then do the same on the claims DataFrame.

# COMMAND ----------

from functools import reduce

billed_list = [556.39, 1200.0, 45264.84, 80.5, 3395.72]
over_1000 = list(filter(lambda x: x > 1000, billed_list))
with_tax = list(map(lambda x: round(x * 1.18, 2), over_1000))
total = reduce(lambda a, b: a + b, with_tax, 0)
print(over_1000, with_tax, round(total, 2))

print(sorted(["PUN01", "HYD01", "KDP01"], key=lambda h: h[-2:]))   # sort by the last two characters

# COMMAND ----------

spark_total = (claims
               .filter(F.col("billed_amount") > 1000)
               .select(F.sum(F.col("billed_amount") * F.lit(Decimal("1.18"))).alias("billed_with_tax"),
                       F.sum(F.col("billed_amount") * F.lit(1.18)).alias("as_double")))
display(spark_total)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.8: Closures and df.transform: a configurable filter step
# MAGIC Build a function that returns a filter step for any hospital and minimum amount, and chain steps with `DataFrame.transform`.

# COMMAND ----------

def only_hospital(hospital_id):
    def step(df):                              # step "closes over" hospital_id
        return df.filter(F.col("hospital_id") == hospital_id)
    return step

def min_billed(amount):
    return lambda df: df.filter(F.col("billed_amount") >= amount)

def with_net(df):
    return df.withColumn("unpaid", F.col("billed_amount") - F.coalesce(F.col("paid_amount"), F.lit(0)))

result = (claims
          .transform(only_hospital("KDP01"))
          .transform(min_billed(50000))
          .transform(with_net)
          .select("claim_id", "hospital_id", "billed_amount", "paid_amount", "unpaid"))
display(result.orderBy(F.col("unpaid").desc()).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.9: functools.reduce to union many DataFrames
# MAGIC The first three days of `claims_daily` have the same columns. Read each day separately (as a loop would) and union them into one DataFrame with `reduce`.

# COMMAND ----------

days = ["2026-12-01", "2026-12-02", "2026-12-03"]
frames = [spark.read.option("header", True).csv(f"{RAW}/claims_daily/ingest_date={d}")
          .withColumn("ingest_date", F.lit(d)) for d in days]
combined = reduce(lambda a, b: a.unionByName(b), frames)
display(combined.groupBy("ingest_date").count().orderBy("ingest_date"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.10: Classes and dataclasses: describe a table load
# MAGIC Describe each load (source path, format, target table, options) as an object instead of loose variables, and give it a method that reads the data.

# COMMAND ----------

from dataclasses import dataclass, field

@dataclass
class TableLoad:
    name: str
    path: str
    fmt: str = "csv"
    options: dict = field(default_factory=lambda: {"header": "true"})

    @property
    def target(self) -> str:
        return tname(f"ch03_{self.name}")

    def read(self):
        return spark.read.format(self.fmt).options(**self.options).load(self.path)

loads = [TableLoad("payers", f"{RAW}/reference/payers.csv"),
         TableLoad("claims", f"{RAW}/claims", fmt="parquet", options={})]
for ld in loads:
    print(ld)
    print("  ->", ld.target, "rows:", ld.read().count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.11: Decorators: time any step, and see that @udf is a decorator
# MAGIC Write a `@timed` decorator that prints how long a function took, then write a tiny Python UDF with the `@udf` decorator.

# COMMAND ----------

import time, functools

def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        out = fn(*args, **kwargs)
        print(f"{fn.__name__} took {time.time() - t0:.2f} s")
        return out
    return wrapper

@timed
def count_status(df, status):
    return df.filter(F.col("claim_status") == status).count()

print("PENDING lines:", count_status(claims, "PENDING"))

# COMMAND ----------

from pyspark.sql.functions import udf

@udf(returnType="string")
def band(amount):
    if amount is None:
        return None
    return "HIGH" if amount >= 50000 else "NORMAL"

display(claims.select("claim_id", "billed_amount", band("billed_amount").alias("band")).limit(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.12: Generators and iterators: process data in batches
# MAGIC Yield claim ids in batches of a fixed size without building every batch in memory, then see the same pattern in an iterator pandas UDF.

# COMMAND ----------

def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]           # a generator: produces one batch at a time

gen = batches(list(range(1, 11)), 4)
print(type(gen).__name__, next(gen), list(gen))

# COMMAND ----------

from typing import Iterator
import pandas as pd
from pyspark.sql.functions import pandas_udf

@pandas_udf("double")
def to_lakh(batches: Iterator[pd.Series]) -> Iterator[pd.Series]:
    factor = 100000.0                              # expensive set-up would go here, once per task
    for s in batches:
        yield s.astype("float64") / factor

display(claims.select("claim_id", "billed_amount", to_lakh("billed_amount").alias("billed_lakh")).limit(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.13: Exceptions: fail clearly, recover where it makes sense
# MAGIC Catch the error Spark raises for a missing column, raise your own clear error for bad input, and see an ANSI cast error with its error class.

# COMMAND ----------

from pyspark.errors import AnalysisException, PySparkException

try:
    claims.select("billed_amt").count()
except AnalysisException as e:
    print("AnalysisException:", e.getCondition())

def require_columns(df, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df

try:
    require_columns(claims, ["claim_id", "network_tier"])
except ValueError as e:
    print("ValueError:", e)
finally:
    print("check finished")

# COMMAND ----------

try:
    spark.sql("SELECT CAST('INR 1,234.50' AS DECIMAL(12,2)) AS amt").collect()
except PySparkException as e:
    print(type(e).__name__, "|", e.getCondition())

display(spark.sql("SELECT try_cast('INR 1,234.50' AS DECIMAL(12,2)) AS amt, try_cast('1234.50' AS DECIMAL(12,2)) AS ok"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.14: Logging and type hints in a pipeline function
# MAGIC Replace `print` with a logger, and add type hints so readers and tools know the function takes and returns a DataFrame.

# COMMAND ----------

import logging
from pyspark.sql import DataFrame

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
log = logging.getLogger("meridian.claims")

def pending_claims(df: DataFrame, hospital_id: str | None = None) -> DataFrame:
    out = df.filter(F.col("claim_status") == "PENDING")
    if hospital_id:
        out = out.filter(F.col("hospital_id") == hospital_id)
    log.info("pending_claims built for hospital=%s", hospital_id or "ALL")
    return out

n_pending = pending_claims(claims, "CHN01").count()
log.info("CHN01 pending lines: %d", n_pending)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.15: Where code runs, and what gets pickled
# MAGIC A UDF uses a Python dict captured in a closure. Measure how big the pickled function is when it captures a small dict and when it captures a big list, and compare with a join.

# COMMAND ----------

from pyspark import cloudpickle

small_lookup = {"HYD01": "Telangana", "KDP01": "Andhra Pradesh", "CHN01": "Tamil Nadu",
                "BLR01": "Karnataka", "VJA01": "Andhra Pradesh", "PUN01": "Maharashtra"}
big_list = list(range(2_000_000))

def state_of_small(h):
    return small_lookup.get(h)

def state_of_big(h):
    return "BIG" if len(big_list) > 0 else h

print("pickled size, small dict closure:", len(cloudpickle.dumps(state_of_small)), "bytes")
print("pickled size, big list closure  :", len(cloudpickle.dumps(state_of_big)), "bytes")

# COMMAND ----------

state_udf = udf(state_of_small, "string")
via_udf = claims.select("hospital_id", state_udf("hospital_id").alias("state")).distinct()
via_join = claims.select("hospital_id").distinct().join(hospitals.select("hospital_id", "state"), "hospital_id")
display(via_udf.orderBy("hospital_id"))
print("same answer:", sorted(via_udf.collect()) == sorted(via_join.select("hospital_id", "state").collect()))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.16: pandas basics you need for pandas UDFs
# MAGIC Bring a small aggregate to pandas, compute a share column with vectorised Series arithmetic, and use a Series-to-Series pandas UDF on the full claims.

# COMMAND ----------

small = claims.groupBy("payer_id").agg(F.count("*").alias("lines")).orderBy("payer_id")
pdf = small.toPandas()                              # only for small results: all rows go to the driver
pdf["share_pct"] = (pdf["lines"] / pdf["lines"].sum() * 100).round(1)
print(type(pdf).__name__, pdf.shape)
print(pdf.sort_values("lines", ascending=False).head(3).to_string(index=False))
print(pdf["lines"].describe()[["mean", "min", "max"]].round(0).to_dict())

# COMMAND ----------

import numpy as np

@pandas_udf("string")
def payer_group(p: pd.Series) -> pd.Series:
    return pd.Series(np.where(p == "PY04", "STATE_SCHEME", "OTHER"))

display(claims.groupBy(payer_group("payer_id").alias("payer_group")).count().orderBy("payer_group"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 3.17: Twelve quick drills (pure Python, each linked to a PySpark idea)
# MAGIC Short exercises with the answers printed. Try each one yourself before reading the code.

# COMMAND ----------

from collections import Counter, defaultdict

statuses = ["PAID", "DENIED", "PAID", "PENDING", "PAID", "PARTIAL", "DENIED"]
# D1 count values (groupBy().count())
counts = {}
for s in statuses:
    counts[s] = counts.get(s, 0) + 1
print("D1", counts, Counter(statuses).most_common(1))

# D2 reverse a rename map (dict comprehension)
rename_map = {"billed_amount": "billed_inr", "paid_amount": "paid_inr"}
print("D2", {new: old for old, new in rename_map.items()})

# D3 flatten a list of lists (flatten / explode)
per_order = [["DR001"], ["DR014", "DR010"], []]
print("D3", [d for items in per_order for d in items])

# D4 build a DDL schema string from two lists (zip + join)
cols, types = ["claim_id", "billed_amount", "service_date"], ["STRING", "DECIMAL(12,2)", "DATE"]
print("D4", ", ".join(f"{c} {t}" for c, t in zip(cols, types)))

# D5 sort tuples by the second value, descending (orderBy(desc))
per_hosp = [("KDP01", 29942), ("HYD01", 274824), ("BLR01", 64913)]
print("D5", sorted(per_hosp, key=lambda kv: kv[1], reverse=True))

# D6 the late-binding closure bug and its fix (closures in loops)
broken = [lambda: h for h in ["HYD01", "KDP01"]]
fixed = [lambda h=h: h for h in ["HYD01", "KDP01"]]
print("D6", [f() for f in broken], [f() for f in fixed])

# COMMAND ----------

# D7 the mutable default argument bug
def add_col_bad(name, cols=[]):
    cols.append(name); return cols
def add_col_good(name, cols=None):
    cols = [] if cols is None else cols
    cols.append(name); return cols
print("D7", add_col_bad("a"), add_col_bad("b"), "|", add_col_good("a"), add_col_good("b"))

# D8 clean a messy name (trim, initcap, regexp_replace)
raw_name = "  pRANAV   rao "
print("D8", repr(" ".join(raw_name.split()).title()))

# D9 group and sum records (groupBy().agg(sum))
rows = [{"h": "HYD01", "amt": 900}, {"h": "KDP01", "amt": 600}, {"h": "HYD01", "amt": 1200}]
totals = defaultdict(int)
for r in rows:
    totals[r["h"]] += r["amt"]
print("D9", dict(totals))

# D10 any / all (exists / forall on arrays)
spo2 = [96, 93, 88, 97]
print("D10", any(v < 90 for v in spo2), all(v >= 85 for v in spo2))

# D11 enumerate and zip (posexplode, arrays_zip)
for pos, (ts, hr) in enumerate(zip(["08:00", "08:05"], [63, 98])):
    print("D11", pos, ts, hr)

# D12 safe nested access (getField / element_at with nulls)
event = {"device": {"device_id": "BM-HYD01-0125"}, "tags": None}
print("D12", event.get("device", {}).get("device_id"), (event.get("tags") or {}).get("ward"))
