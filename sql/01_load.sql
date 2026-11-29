-- Load the eight FAERS quarters into raw tables (all columns as text, quarter recorded).
-- FAERS ASCII files are '$'-delimited with no quoting. Rows with the wrong number of fields
-- are not silently dropped: DuckDB stores them in reject_errors and the pipeline reports them.
-- {{raw_dir}} is filled in by src/build_database.py.

CREATE OR REPLACE TABLE raw_demo AS
SELECT regexp_extract(filename, '(\d{4}Q\d)', 1) AS quarter, * EXCLUDE (filename)
FROM read_csv('{{raw_dir}}/*/DEMO.txt', delim = '$', header = true, quote = '', escape = '',
              all_varchar = true, filename = true, store_rejects = true,
              rejects_table = 'rejects_demo', rejects_scan = 'scan_demo');

CREATE OR REPLACE TABLE raw_drug AS
SELECT regexp_extract(filename, '(\d{4}Q\d)', 1) AS quarter, * EXCLUDE (filename)
FROM read_csv('{{raw_dir}}/*/DRUG.txt', delim = '$', header = true, quote = '', escape = '',
              all_varchar = true, filename = true, store_rejects = true,
              rejects_table = 'rejects_drug', rejects_scan = 'scan_drug');

CREATE OR REPLACE TABLE raw_reac AS
SELECT regexp_extract(filename, '(\d{4}Q\d)', 1) AS quarter, * EXCLUDE (filename)
FROM read_csv('{{raw_dir}}/*/REAC.txt', delim = '$', header = true, quote = '', escape = '',
              all_varchar = true, filename = true, store_rejects = true,
              rejects_table = 'rejects_reac', rejects_scan = 'scan_reac');

CREATE OR REPLACE TABLE raw_outc AS
SELECT regexp_extract(filename, '(\d{4}Q\d)', 1) AS quarter, * EXCLUDE (filename)
FROM read_csv('{{raw_dir}}/*/OUTC.txt', delim = '$', header = true, quote = '', escape = '',
              all_varchar = true, filename = true, store_rejects = true,
              rejects_table = 'rejects_outc', rejects_scan = 'scan_outc');

-- Deleted-case lists: one caseid per line, no header, sometimes a blank first line.
CREATE OR REPLACE TABLE raw_deleted AS
SELECT DISTINCT trim(caseid) AS caseid
FROM read_csv('{{raw_dir}}/*/DELETED.txt', columns = {'caseid': 'VARCHAR'}, header = false,
              delim = '$', quote = '', escape = '')
WHERE trim(coalesce(caseid, '')) <> '';
