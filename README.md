# DataFlow | Incremental media ingestion
Nandini Mehrotra · IIIT Allahabad · ECE 2028

How can a dataset refresh preserve every source path without storing identical bytes twice?
This Python + SQLite prototype uses two keys. A path identifies a source record. A SHA-256 digest identifies its stored bytes. Two identical images therefore retain two paths but share one object.

## Run locally (Python 3.10+)
Extract the folder and open a terminal inside it. Windows users can substitute py for python.

    python -m pip install -r requirements.txt
    python demo.py
    python -m unittest -v

The demo generates 250 random PNGs, 250 mono WAVs, 250 captions, 250 copied PNGs and 10 broken WAVs in a temporary directory. It prints JSON and removes the temporary data. Compare counts with results.json. PNG byte sizes may vary by encoder version.

## Use your own trusted local folder
    python pipeline.py ./samples ./store

Use separate input and output folders. Repeat the command after changing a file. Inspect store/catalog.db in a SQLite viewer.

    SELECT path, metadata FROM files WHERE digest IS NOT NULL LIMIT 10;
    SELECT path, error FROM files WHERE error IS NOT NULL;
    SELECT * FROM duplicates ORDER BY avoided_bytes DESC;
    SELECT digest, group_concat(path) FROM files GROUP BY digest HAVING count(*)>1 AND digest IS NOT NULL;

The file at store/objects/<digest> holds original bytes. JSON metadata records image dimensions, WAV duration and channels, or UTF-8 word count. Invalid records retain an error type and are retried. Inputs remain untouched.

## Recovery and tradeoffs
Each new object is renamed into place before its path record commits. Rerun after interruption. An already written object can be reused if the SQL transaction did not finish. Per-file commits favor recovery over bulk throughput.

Single writer, small trusted files read into memory, stable input during each run. The skip check relies on size and modification time plus object existence. Same-size edits with preserved timestamps and stored-object corruption can go undetected. Deleted paths and unreferenced objects are retained. Use a fresh store for a clean snapshot. Exact matches only. No video, network collection, cloud service or model training. Do not share the local catalog publicly because it includes absolute paths.

## Results
The first run wrote 750 objects for 1,000 valid paths. 793,000 of 1,802,140 input payload bytes were duplicate copies in this synthetic fixture. This excludes SQLite, filesystem overhead and the original inputs. Repeat writes were zero. One changed caption caused one new write. This measures correctness on designed inputs, not real-world duplicate prevalence or throughput.
