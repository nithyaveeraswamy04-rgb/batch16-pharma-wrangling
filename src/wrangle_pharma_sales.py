# ==========================================================
# Batch 16 Python Task 3
# Multi-Source Data Wrangling, Transformations & Life Sciences Business Rules
# Script Name: wrangle_pharma_sales.py

# Objective:
# Build a PostgreSQL pipeline that harmonizes and joins ERP orders, field adjustments,
# and drug pricing, then quarantines invalid rows and publishes sales and territory outputs.
#
# Core learning objectives:
# - Multi-source key harmonization and left/inner joins with pd.merge.
# - Vectorized quarantine of invalid quantities, unmapped drugs, and missing HCP IDs.
# - Field override priority over ERP values using combine_first or np.where.
# - Rebate caps with np.minimum/.clip() and revenue tiers with np.select.
# - Grouped territory rollups with groupby().agg() and conditional aggregations.

# Created By: Nithya Malliga. V
# Created Date: 16/12/2026

# Comments:
# - Reads ERP orders, field adjustments, and drug pricing, then standardizes and joins the sources.
# - Quarantines invalid orders and applies status overrides, rebate caps, and cold-chain fees.
# - Calculates net revenue and tiers, summarizes territory performance, and loads all outputs
#   transactionally into PostgreSQL with step-by-step logging.

# ----------------------------------------------------------
# Pseudocode:
# START
# Step 1: Import the libraries needed for configuration, logging, wrangling, and database access.
# Step 2: Resolve the project directory and read database, path, and business-rule settings.
# Step 3: Configure logging to write progress to both the console and the run log.
# Step 4: Connect to PostgreSQL and create the required output tables from the SQL schema.
# Step 5: Read the ERP orders, field adjustments, and drug pricing CSV files.
# Step 6: Trim text, normalize identifiers and categories, and convert blank values to missing.
# Step 7: Keep the latest ERP row per order and deduplicate field adjustments.
# Step 8: Check HCP IDs, vial quantities, and drug codes; send rejected orders to quarantine.
# Step 9: Enrich valid orders with drug pricing and matching field adjustments.
# Step 10: Apply field status and rebate overrides, exclude cancelled orders, and standardize dates.
# Step 11: Cap rebates and calculate gross revenue, rebates, cold-chain fees, and net revenue.
# Step 12: Assign a revenue tier to each billable order using the configured thresholds.
# Step 13: Aggregate order counts, delivery counts, vial counts, and revenue by territory.
# Step 14: In one transaction, replace the sales, quarantine, and territory summary table contents.
# Step 15: Log loaded row counts, report completion, and close the database connection.
# END
# ----------------------------------------------------------

# ==========================================================

from __future__ import annotations

import configparser
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text


# ----------------------------------------------------------
# PROJECT PATH AND CONFIGURATION
# ----------------------------------------------------------

# Find the main project directory from this script's location.
BASE_DIR = Path(__file__).resolve().parents[1]

# Locate the local configuration file (excluded from Git).
CONFIG_FILE = BASE_DIR / "config" / "settings.ini"


def load_configuration():
    """Read settings and resolve configured paths relative to the project."""
    # Create a parser for the INI configuration file.
    config = configparser.ConfigParser()

    # Require settings.ini so database details are not guessed.
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"Configuration file not found: {CONFIG_FILE}")

    # Read database, path, and business-rule settings.
    config.read(CONFIG_FILE, encoding="utf-8")
    db_config = config["database"]
    paths_config = config["paths"]

    # Convert configured relative paths to absolute project paths.
    incoming_dir = BASE_DIR / paths_config["incoming_dir"]
    sql_init_file = BASE_DIR / paths_config["sql_init_file"]
    log_file = BASE_DIR / paths_config["log_file"]

    return config, db_config, incoming_dir, sql_init_file, log_file


def configure_logging(log_path: Path) -> logging.Logger:
    """Log each pipeline event to stdout and the requested persistent run log."""
    # Create the logs directory when the project is first run.
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Configure one named logger and avoid duplicate handlers on repeat runs.
    logger = logging.getLogger("pharma_wrangling")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    # Use the same timestamped format for console and file output.
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")

    # Send each log record to both the terminal and the run log.
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger


def standardize_text(frame: pd.DataFrame, uppercase_columns: set[str]) -> pd.DataFrame:
    """Trim text, uppercase key/category columns, and convert blanks to missing values."""
    # Normalize text fields while leaving numeric and Boolean fields untouched.
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        # Trim whitespace and treat blank strings as missing values.
        values = frame[column].astype("string").str.strip()
        values = values.mask(values.eq(""), pd.NA)
        # Standardize identifiers and categories to uppercase where requested.
        if column in uppercase_columns:
            values = values.str.upper()
        frame[column] = values
    # Keep physician name formatting consistent across source files.
    if "hcp_name" in frame.columns:
        frame["hcp_name"] = frame["hcp_name"].str.upper()
    return frame


def run_pipeline() -> None:
    # ----------------------------------------------------------
    # PART A: CONFIGURATION, LOGGING, AND DATABASE SCHEMA SETUP
    # ----------------------------------------------------------
    # Load configuration values and resolve all paths from the project root.
    config, db_config, incoming_dir, sql_path, log_path = load_configuration()

    # Initialize console and file logging before starting database work.
    logger = configure_logging(log_path)
    logger.info("wrangle_pharma_sales.py started")

    try:
        logger.info("step_1: Reading configuration file started")
        max_rebate = config.getfloat("business_rules", "max_allowed_rebate_pct")
        cold_surcharge = config.getfloat("business_rules", "cold_chain_surcharge_per_vial")
        platinum_threshold = config.getfloat("business_rules", "platinum_order_threshold")
        gold_threshold = config.getfloat("business_rules", "gold_order_threshold")
        # Prefer PostgreSQL settings; support a URL only when one is explicitly supplied.
        db_url = config.get("database", "url", fallback="")
        if not db_url:
            from urllib.parse import quote_plus
            # Allow a local environment variable to override the ignored INI password.
            password = quote_plus(os.environ.get("PHARMA_DB_PASSWORD", db_config.get("password", "")))
            db_url = f"postgresql+psycopg2://{db_config['user']}:{password}@{db_config['host']}:{db_config['port']}/{db_config['dbname']}"
        if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
            sqlite_file = BASE_DIR / db_url.removeprefix("sqlite:///")
            db_url = "sqlite:///" + sqlite_file.as_posix()
        logger.info("step_1 completed successfully")

        # Connect with SQLAlchemy and create any missing output tables.
        logger.info("step_2: Connecting to database")
        engine = create_engine(db_url, future=True)
        with engine.begin() as conn:
            # Read the table definitions from the configured schema file.
            schema_sql = sql_path.read_text(encoding="utf-8")
            if engine.dialect.name == "sqlite":
                schema_sql = schema_sql.replace("quarantine_id SERIAL PRIMARY KEY", "quarantine_id INTEGER PRIMARY KEY AUTOINCREMENT")
            for statement in schema_sql.split(";"):
                if statement.strip():
                    conn.exec_driver_sql(statement)
        logger.info("step_2 connecting to database successfully")

        # ----------------------------------------------------------
        # PART B: SOURCE LOADING, STANDARDIZATION, DEDUPLICATION, AND QUARANTINE
        # ----------------------------------------------------------
        # Read ERP orders, field adjustments, and drug pricing into separate DataFrames.
        logger.info("step_3: Reading the three incoming CSV files")
        erp = pd.read_csv(incoming_dir / "erp_pharmacy_orders.csv", dtype="string")
        adjustments = pd.read_csv(incoming_dir / "field_sales_adjustments.csv", dtype="string")
        pricing = pd.read_csv(incoming_dir / "drug_pricing_master.csv", dtype="string")
        # These identifiers and categories must use the same uppercase format.
        key_columns = {"order_id", "hcp_id", "drug_code", "territory", "erp_status", "override_status"}
        erp = standardize_text(erp, key_columns)
        adjustments = standardize_text(adjustments, key_columns)
        pricing = standardize_text(pricing, key_columns)
        # Keep the last ERP row for each order and one adjustment per order key.
        erp = erp.drop_duplicates(subset=["order_id"], keep="last").copy()
        adjustments = adjustments.drop_duplicates(subset=["order_id"], keep="last").copy()
        logger.info("step_3 successfully completed; ERP unique orders=%d", len(erp))

        logger.info("step_4: Applying validation rules and routing rejects to quarantine")
        # Parse vial counts; invalid numeric values become missing and are quarantined.
        erp["vials_qty"] = pd.to_numeric(erp["vials_qty"], errors="coerce")
        known_drugs = set(pricing["drug_code"].dropna())
        missing_hcp = erp["hcp_id"].isna()
        invalid_qty = erp["vials_qty"].isna() | erp["vials_qty"].le(0)
        unknown_drug = erp["drug_code"].isna() | ~erp["drug_code"].isin(known_drugs)
        # Apply rejection rules in priority order so each invalid order gets one reason.
        rejection_reason = np.select(
            [missing_hcp, invalid_qty, unknown_drug],
            ["Missing mandatory HCP ID", "Invalid non-positive vial quantity", "Unknown or missing drug code"],
            default="",
        )
        rejected_mask = rejection_reason != ""
        # Preserve original identifying fields and the rejection reason for auditing.
        quarantine = erp.loc[rejected_mask, ["order_id", "hcp_id", "drug_code", "vials_qty"]].copy()
        quarantine.columns = ["raw_order_id", "raw_hcp_id", "raw_drug_code", "raw_vials_qty"]
        quarantine["raw_vials_qty"] = quarantine["raw_vials_qty"].astype("Int64").astype("string")
        quarantine["rejection_reason"] = rejection_reason[rejected_mask]
        # Send only compliant orders forward to enrichment and billing logic.
        valid = erp.loc[~rejected_mask].copy()
        logger.info("step_4 completed; accepted=%d quarantined=%d", len(valid), len(quarantine))

        # ----------------------------------------------------------
        # PART C: ENRICHMENT, OVERRIDES, AND REVENUE CALCULATIONS
        # ----------------------------------------------------------
        # Convert master values and adjustment percentages to calculation-ready types.
        logger.info("step_5: Enriching orders and applying field overrides")
        pricing["wac_unit_price"] = pd.to_numeric(pricing["wac_unit_price"], errors="coerce")
        pricing["requires_cold_chain"] = pricing["requires_cold_chain"].str.lower().map({"true": True, "false": False})
        adjustments["override_rebate_pct"] = pd.to_numeric(adjustments["override_rebate_pct"], errors="coerce")
        valid["erp_rebate_pct"] = pd.to_numeric(valid["erp_rebate_pct"], errors="coerce")
        # Attach drug catalog values and matching field adjustments with left joins.
        enriched = valid.merge(pricing, on="drug_code", how="left", validate="many_to_one")
        enriched = enriched.merge(adjustments, on="order_id", how="left", validate="one_to_one")
        # Field status overrides ERP status when a field value is present.
        enriched["order_status"] = enriched["override_status"].combine_first(enriched["erp_status"])
        # Exclude cancelled orders from billing while keeping them outside quarantine.
        enriched = enriched.loc[enriched["order_status"].ne("CANCELLED")].copy()
        # Harmonize mixed date formats into ISO YYYY-MM-DD values.
        enriched["order_date"] = pd.to_datetime(enriched["order_date"], format="mixed", dayfirst=True, errors="raise").dt.strftime("%Y-%m-%d")
        enriched["vials_qty"] = enriched["vials_qty"].astype("int64")
        enriched["wac_unit_price"] = enriched["wac_unit_price"].astype(float)
        # Prefer field rebate, then ERP rebate, default to zero, and cap at policy maximum.
        enriched["applied_rebate_pct"] = np.minimum(
            enriched["override_rebate_pct"].combine_first(enriched["erp_rebate_pct"]).fillna(0.0), max_rebate
        )
        # Calculate gross, rebate, cold-chain fee, and final net revenue per order.
        enriched["gross_amount"] = (enriched["vials_qty"] * enriched["wac_unit_price"]).round(2)
        enriched["rebate_amount"] = (enriched["gross_amount"] * enriched["applied_rebate_pct"] / 100.0).round(2)
        enriched["cold_chain_fee"] = np.where(
            enriched["requires_cold_chain"], enriched["vials_qty"] * cold_surcharge, 0.0
        ).round(2)
        enriched["final_net_revenue"] = (
            enriched["gross_amount"] - enriched["rebate_amount"] + enriched["cold_chain_fee"]
        ).round(2)
        # Assign a revenue tier based on the configured thresholds.
        enriched["revenue_tier"] = np.select(
            [enriched["final_net_revenue"] >= platinum_threshold, enriched["final_net_revenue"] >= gold_threshold],
            ["PLATINUM", "GOLD"], default="STANDARD",
        )
        sales_columns = [
            "order_id", "hcp_id", "hcp_name", "territory", "drug_code", "brand_name", "therapeutic_area",
            "requires_cold_chain", "vials_qty", "wac_unit_price", "applied_rebate_pct", "gross_amount",
            "rebate_amount", "cold_chain_fee", "final_net_revenue", "order_date", "order_status", "revenue_tier",
        ]
        # Match the final output column order to the database table definition.
        sales = enriched[sales_columns].copy()
        logger.info("step_5 completed; billable sales=%d", len(sales))

        # ----------------------------------------------------------
        # PART D: TERRITORY PERFORMANCE SUMMARY
        # ----------------------------------------------------------
        # Roll up counts, vials, cold-chain volume, and revenue by territory.
        logger.info("step_6: Building territory performance summary")
        summary = sales.groupby("territory", as_index=False).agg(
            total_valid_orders=("order_id", "count"),
            delivered_orders=("order_status", lambda values: int(values.eq("DELIVERED").sum())),
            total_vials_sold=("vials_qty", "sum"),
            cold_chain_vials=("vials_qty", lambda values: int(values[sales.loc[values.index, "requires_cold_chain"]].sum())),
            total_net_revenue=("final_net_revenue", "sum"),
        )
        # Round currency metrics and calculate the average revenue per order.
        summary["total_net_revenue"] = summary["total_net_revenue"].round(2)
        summary["avg_order_revenue"] = (summary["total_net_revenue"] / summary["total_valid_orders"]).round(2)
        summary = summary.sort_values("territory").reset_index(drop=True)
        logger.info("step_6 completed; territories=%d", len(summary))

        # ----------------------------------------------------------
        # PART E: IDEMPOTENT DATABASE PERSISTENCE
        # ----------------------------------------------------------
        # Replace all target rows in a single transaction for a repeatable pipeline run.
        logger.info("step_7: Persisting outputs in one transaction")
        with engine.begin() as conn:
            # Clear the previous run before inserting the newly prepared data.
            for table in ("wrangled_specialty_sales", "quarantine_rejected_orders", "territory_performance_summary"):
                conn.execute(text(f"DELETE FROM {table}"))
            # Append DataFrames without pandas index columns inside this transaction.
            sales.to_sql("wrangled_specialty_sales", con=conn, if_exists="append", index=False)
            quarantine.to_sql("quarantine_rejected_orders", con=conn, if_exists="append", index=False)
            summary.to_sql("territory_performance_summary", con=conn, if_exists="append", index=False)
        logger.info("step_7 completed; wrangled_specialty_sales=%d quarantine_rejected_orders=%d territory_performance_summary=%d", len(sales), len(quarantine), len(summary))
        logger.info("Pipeline completed successfully")
        engine.dispose()
    except Exception:
        logger.exception("Pipeline failed")
        raise


if __name__ == "__main__":
    run_pipeline()
