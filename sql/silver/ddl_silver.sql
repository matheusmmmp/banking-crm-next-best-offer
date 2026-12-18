-- Reference DDL for Databricks / Delta Lake Silver & Quarantine layers (E2 preparation).
-- STATUS: NOT EXECUTED (requires Spark/Delta runtime validation).
-- Contract: unique (customer_id, as_of_month); product indicators strictly in {0, 1, NULL}.
-- Never coerce NULL or missing monthly rows into 0.

CREATE TABLE IF NOT EXISTS ${NBO_CATALOG}.${NBO_SCHEMA}.silver_customer_snapshots (
    customer_id BIGINT NOT NULL,
    as_of_month DATE NOT NULL,
    ind_ahor_fin_ult1 TINYINT,
    ind_aval_fin_ult1 TINYINT,
    ind_cco_fin_ult1 TINYINT,
    ind_cder_fin_ult1 TINYINT,
    ind_cno_fin_ult1 TINYINT,
    ind_ctju_fin_ult1 TINYINT,
    ind_ctma_fin_ult1 TINYINT,
    ind_ctop_fin_ult1 TINYINT,
    ind_ctpp_fin_ult1 TINYINT,
    ind_deco_fin_ult1 TINYINT,
    ind_deme_fin_ult1 TINYINT,
    ind_dela_fin_ult1 TINYINT,
    ind_ecue_fin_ult1 TINYINT,
    ind_fond_fin_ult1 TINYINT,
    ind_hip_fin_ult1 TINYINT,
    ind_plan_fin_ult1 TINYINT,
    ind_pres_fin_ult1 TINYINT,
    ind_reca_fin_ult1 TINYINT,
    ind_tjcr_fin_ult1 TINYINT,
    ind_valo_fin_ult1 TINYINT,
    ind_viv_fin_ult1 TINYINT,
    ind_nomina_ult1 TINYINT,
    ind_nom_pens_ult1 TINYINT,
    ind_recibo_ult1 TINYINT,
    data_version STRING NOT NULL,
    run_id STRING NOT NULL,
    ingest_ts TIMESTAMP NOT NULL
)
USING DELTA
PARTITIONED BY (as_of_month)
TBLPROPERTIES (
    'delta.autoOptimize.optimizeWrite' = 'true'
);

CREATE TABLE IF NOT EXISTS ${NBO_CATALOG}.${NBO_SCHEMA}.silver_quarantine (
    customer_id STRING,
    raw_fecha_dato STRING,
    quarantine_reason STRING NOT NULL,
    source_file STRING NOT NULL,
    data_version STRING NOT NULL,
    run_id STRING NOT NULL,
    ingest_ts TIMESTAMP NOT NULL
)
USING DELTA
PARTITIONED BY (run_id);
