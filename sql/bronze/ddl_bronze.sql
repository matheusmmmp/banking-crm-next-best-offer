-- Reference DDL for Databricks / Delta Lake Bronze layer (E2 preparation).
-- STATUS: NOT EXECUTED (requires authorized Kaggle raw CSVs and Spark/Delta runtime).
-- Replace ${NBO_CATALOG} and ${NBO_SCHEMA} with target Unity Catalog / schema.

CREATE TABLE IF NOT EXISTS ${NBO_CATALOG}.${NBO_SCHEMA}.bronze_santander_raw (
    fecha_dato STRING,
    ncodpers BIGINT,
    ind_empleado STRING,
    pais_residencia STRING,
    sexo STRING,
    age STRING,
    fecha_alta STRING,
    ind_nuevo STRING,
    antiguedad STRING,
    indrel STRING,
    ult_fec_cli_1t STRING,
    indrel_1mes STRING,
    tiprel_1mes STRING,
    indresi STRING,
    indext STRING,
    conyuemp STRING,
    canal_entrada STRING,
    indfall STRING,
    tipodom STRING,
    cod_prov STRING,
    nomprov STRING,
    ind_actividad_cliente STRING,
    renta STRING,
    segmento STRING,
    ind_ahor_fin_ult1 STRING,
    ind_aval_fin_ult1 STRING,
    ind_cco_fin_ult1 STRING,
    ind_cder_fin_ult1 STRING,
    ind_cno_fin_ult1 STRING,
    ind_ctju_fin_ult1 STRING,
    ind_ctma_fin_ult1 STRING,
    ind_ctop_fin_ult1 STRING,
    ind_ctpp_fin_ult1 STRING,
    ind_deco_fin_ult1 STRING,
    ind_deme_fin_ult1 STRING,
    ind_dela_fin_ult1 STRING,
    ind_ecue_fin_ult1 STRING,
    ind_fond_fin_ult1 STRING,
    ind_hip_fin_ult1 STRING,
    ind_plan_fin_ult1 STRING,
    ind_pres_fin_ult1 STRING,
    ind_reca_fin_ult1 STRING,
    ind_tjcr_fin_ult1 STRING,
    ind_valo_fin_ult1 STRING,
    ind_viv_fin_ult1 STRING,
    ind_nomina_ult1 STRING,
    ind_nom_pens_ult1 STRING,
    ind_recibo_ult1 STRING,
    source_file STRING NOT NULL,
    file_sha256 STRING NOT NULL,
    ingest_ts TIMESTAMP NOT NULL,
    data_version STRING NOT NULL,
    run_id STRING NOT NULL
)
USING DELTA
PARTITIONED BY (fecha_dato)
TBLPROPERTIES (
    'delta.autoOptimize.optimizeWrite' = 'true'
);
