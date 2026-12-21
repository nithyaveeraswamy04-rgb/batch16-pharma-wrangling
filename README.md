# Batch 16 Pharma Wrangling

A reproducible pandas pipeline that reconciles ERP pharmacy orders, field sales adjustments, and the drug pricing catalog. It standardizes keys, routes invalid orders to quarantine, applies status/rebate overrides and pricing rules, computes net revenue and regional rollups, then replaces the three PostgreSQL output tables in a single transaction.

## Configure PostgreSQL

1. Install dependencies: `python -m pip install -r requirements.txt`
2. Update `config/settings.ini` with the PostgreSQL host, port, database, username, and password. This file is ignored by Git. You may instead set `PHARMA_DB_PASSWORD` in the environment to supply the password securely.
3. Ensure the database exists and the configured user can create tables and write rows.
4. Run `python src/wrangle_pharma_sales.py` from any working directory.

The schema is initialized from `sql/create_wrangled_tables.sql`. Paths resolve relative to this project. Execution progress and record counts go to both the console and `logs/wrangling_run.log`.

Outputs are `wrangled_specialty_sales`, `quarantine_rejected_orders`, and `territory_performance_summary`.
