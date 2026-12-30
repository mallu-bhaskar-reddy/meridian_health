# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Chapter 4: SparkSession, SparkContext and RDDs
# MAGIC Problem statements 4.1 to 4.12. Run `00_setup` first (the next cell does it).
# MAGIC **Compute:** RDD code needs **Dedicated access mode** (cluster `hc-pyspark-lab`). RDD APIs are not supported on Standard access mode or serverless.

# COMMAND ----------

# MAGIC %run ./00_setup

# COMMAND ----------

dbutils.fs.rm(f"{WORK}/ch04", True)        # start clean: this chapter writes under WORK/ch04

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.1: Meet the SparkSession and the SparkContext
# MAGIC Print what the session knows about itself: Spark version, application name, master, default parallelism, and one SQL setting. On Databricks `spark` and `sc` already exist.

# COMMAND ----------

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()   # returns the existing session on Databricks
sc = spark.sparkContext                      # the RDD entry point (Dedicated access mode)

print("Spark version     :", spark.version)
print("App name          :", sc.appName)
print("Master            :", sc.master)
print("Default parallelism:", sc.defaultParallelism)
print("Shuffle partitions:", spark.conf.get("spark.sql.shuffle.partitions"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.2: Create an RDD from a Python list and see its partitions
# MAGIC Put twelve claim amounts into an RDD with three partitions, and print which values ended up in which partition with `glom()`.

# COMMAND ----------

amounts = [556.39, 1200.0, 45264.84, 80.5, 3395.72, 600.0, 15000.0, 920.75, 250.0, 78000.0, 410.1, 5100.0]
amounts_rdd = sc.parallelize(amounts, numSlices=3)
print("partitions:", amounts_rdd.getNumPartitions())
print(amounts_rdd.glom().collect())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.3: Basic transformations and actions on the amounts
# MAGIC Keep amounts of at least 1,000, add 18% GST, and return the count, the total, the largest three and the first two values.

# COMMAND ----------

big = amounts_rdd.filter(lambda a: a >= 1000)           # transformation (narrow)
with_gst = big.map(lambda a: round(a * 1.18, 2))         # transformation (narrow)

print("count  :", with_gst.count())                      # action
print("total  :", round(with_gst.reduce(lambda x, y: x + y), 2))   # action
print("top 3  :", with_gst.top(3))                       # action
print("take 2 :", with_gst.take(2))                      # action
print("sum()  :", round(with_gst.sum(), 2), "| mean:", round(with_gst.mean(), 2))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.4: Read the discharge notes as an RDD of lines
# MAGIC The clinical team keeps discharge summaries as plain text, one sentence per line. Read the file, count the lines and look at the first two.

# COMMAND ----------

notes = sc.textFile(f"{RAW}/text/discharge_notes.txt")
print("partitions:", notes.getNumPartitions())
print("lines     :", notes.count())
for line in notes.take(2):
    print(" ", line)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.5: Word count, the "hello world" of Spark
# MAGIC Find the ten most frequent words in the discharge notes, ignoring case, punctuation and a short list of stop words.

# COMMAND ----------

import re

STOP = {"with", "and", "in", "at", "the", "of", "for", "a", "to"}

words = (notes
         .flatMap(lambda line: re.findall(r"[a-z]+", line.lower()))   # one line -> many words
         .filter(lambda w: w not in STOP))
pairs = words.map(lambda w: (w, 1))                                     # pair RDD (key, value)
counts = pairs.reduceByKey(lambda a, b: a + b)                          # wide: shuffle by key
top10 = counts.takeOrdered(10, key=lambda kv: -kv[1])
for w, c in top10:
    print(f"{w:<14}{c:>6}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.6: Read the lineage of the word count
# MAGIC Before running anything else, print the lineage Spark keeps for `counts`. Find the shuffle boundary.

# COMMAND ----------

print(counts.toDebugString().decode("utf-8"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.7: reduceByKey versus groupByKey on billed amounts per hospital
# MAGIC Total the billed amount per hospital from the claims, once with `reduceByKey` and once with `groupByKey`, and compare how much data each one shuffles.

# COMMAND ----------

claims = spark.read.parquet(f"{RAW}/claims")
hb = claims.select("hospital_id", "billed_amount").rdd.map(lambda r: (r.hospital_id, float(r.billed_amount)))

by_reduce = hb.reduceByKey(lambda a, b: a + b)
by_group = hb.groupByKey().mapValues(sum)

print(sorted((h, round(v, 2)) for h, v in by_reduce.collect()))
print(sorted((h, round(v, 2)) for h, v in by_group.collect()) == sorted((h, round(v, 2)) for h, v in by_reduce.collect()))

# COMMAND ----------

import time

for label, rdd in [("reduceByKey", by_reduce), ("groupByKey", by_group)]:
    t0 = time.time(); rdd.count(); print(f"{label:<12} {time.time() - t0:.2f} s (local run, 2 cores)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.8: mapPartitions: do expensive set-up once per partition
# MAGIC A banding rule needs a lookup that is costly to build. Build it once per partition (not once per row) and band every claim line.

# COMMAND ----------

def band_partition(rows):
    thresholds = [(50000, "HIGH"), (5000, "MEDIUM"), (0, "LOW")]   # imagine this is expensive to build
    for hospital_id, amount in rows:
        for limit, label in thresholds:
            if amount >= limit:
                yield (label, 1)
                break

bands = hb.mapPartitions(band_partition).reduceByKey(lambda a, b: a + b)
print(sorted(bands.collect()))

per_partition = hb.mapPartitionsWithIndex(lambda i, it: [(i, sum(1 for _ in it))]).collect()
print("rows per partition:", per_partition)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.9: Pair RDD joins, distinct and union
# MAGIC Attach hospital names to the totals with a pair RDD join, list the distinct payers per hospital for KDP01, and union two small RDDs.

# COMMAND ----------

names = (sc.textFile(f"{RAW}/reference/hospitals.csv")
         .filter(lambda line: not line.startswith("hospital_id"))     # drop the header line
         .map(lambda line: line.split(","))
         .map(lambda f: (f[0], f[1])))                                 # (hospital_id, hospital_name)

joined = by_reduce.join(names)                                         # (id, (total, name))
for hid, (total, name) in sorted(joined.collect(), key=lambda kv: -kv[1][0]):
    print(f"{hid}  {name:<20} {total:>18,.2f}")

# COMMAND ----------

kdp_payers = (claims.filter("hospital_id = 'KDP01'").select("payer_id").rdd
              .map(lambda r: r.payer_id).distinct())
print("KDP01 payers:", sorted(kdp_payers.collect()))

a = sc.parallelize(["HYD01", "KDP01"]); b = sc.parallelize(["KDP01", "CHN01"])
print("union        :", a.union(b).collect())
print("union+distinct:", sorted(a.union(b).distinct().collect()))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.10: Save the word counts as text files
# MAGIC Write the full word counts as tab-separated text to the work volume, then read the folder back and count the part files.

# COMMAND ----------

out_path = f"{WORK}/ch04/word_counts"
counts.map(lambda kv: f"{kv[0]}\t{kv[1]}").coalesce(2).saveAsTextFile(out_path)

files = [f.name for f in dbutils.fs.ls(out_path)]
print(files)
print("lines read back:", sc.textFile(out_path).count(), "| distinct words:", counts.count())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.11: Persist an RDD that is reused
# MAGIC The `words` RDD feeds three different questions. Cache it, check its storage level, time the first and second use, and release it.

# COMMAND ----------

from pyspark import StorageLevel

words.persist(StorageLevel.MEMORY_ONLY)        # same as words.cache() for an RDD
print("storage level:", words.getStorageLevel())

t0 = time.time(); total_words = words.count(); t1 = time.time()
distinct_words = words.distinct().count(); t2 = time.time()
long_words = words.filter(lambda w: len(w) > 10).count(); t3 = time.time()
print(f"total={total_words} distinct={distinct_words} long={long_words}")
print(f"first use {t1 - t0:.2f} s, later uses {t2 - t1:.2f} s and {t3 - t2:.2f} s (local run, 2 cores)")
words.unpersist()
print("after unpersist:", words.getStorageLevel())

# COMMAND ----------

# MAGIC %md
# MAGIC ### Problem 4.12: From RDD to DataFrame and back, and why DataFrames win
# MAGIC Turn the word counts into a DataFrame and query it with SQL, then write the same word count with the DataFrame API and compare plans and timing.

# COMMAND ----------

wc_df = counts.toDF(["word", "n"])                      # RDD of tuples -> DataFrame
wc_df.printSchema()
wc_df.createOrReplaceTempView("v_word_counts")
display(spark.sql("SELECT word, n FROM v_word_counts ORDER BY n DESC, word LIMIT 5"))

rows = wc_df.limit(2).rdd.collect()                     # DataFrame -> RDD of Row objects
print(rows, rows[0].word)

# COMMAND ----------

from pyspark.sql import functions as F
import time

STOP = {"with", "and", "in", "at", "the", "of", "for", "a", "to"}

notes_df = spark.read.text(f"{RAW}/text/discharge_notes.txt")
wc_api = (notes_df
          .select(F.explode(F.split(F.lower("value"), "[^a-z]+")).alias("word"))
          .filter((F.col("word") != "") & (~F.col("word").isin(list(STOP))))
          .groupBy("word").count()
          .orderBy(F.col("count").desc(), "word"))
display(wc_api.limit(5))

# COMMAND ----------

# t0 = time.time(); 
# counts.takeOrdered(10, key=lambda kv: -kv[1]); t_rdd = time.time() - t0
t0 = time.time();
wc_api.limit(10).collect(); t_df = time.time() - t0
# print(f"RDD word count {t_rdd:.2f} s | DataFrame word count {t_df:.2f} s (local run, 2 cores)")
wc_api.explain()
