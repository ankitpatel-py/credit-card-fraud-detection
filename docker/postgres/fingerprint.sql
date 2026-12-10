SET TIME ZONE 'UTC';

BEGIN TRANSACTION
ISOLATION LEVEL REPEATABLE READ
READ ONLY;

-- ==========================================
-- TABLE CONTENTS
-- ==========================================

SELECT
    'transactions',
    COUNT(*),
    COALESCE(MAX(id), 0),
    MD5(
        COALESCE(
            STRING_AGG(
                TO_JSONB(t)::TEXT,
                E'\n'
                ORDER BY id
            ),
            ''
        )
    )
FROM public.transactions AS t;

SELECT
    'predictions',
    COUNT(*),
    COALESCE(MAX(id), 0),
    MD5(
        COALESCE(
            STRING_AGG(
                TO_JSONB(p)::TEXT,
                E'\n'
                ORDER BY id
            ),
            ''
        )
    )
FROM public.predictions AS p;

SELECT
    'fraud_alerts',
    COUNT(*),
    COALESCE(MAX(id), 0),
    MD5(
        COALESCE(
            STRING_AGG(
                TO_JSONB(a)::TEXT,
                E'\n'
                ORDER BY id
            ),
            ''
        )
    )
FROM public.fraud_alerts AS a;


-- ==========================================
-- TABLE COLUMN DEFINITIONS
-- ==========================================

SELECT
    'COLUMN',
    table_name,
    ordinal_position,
    column_name,
    data_type,
    is_nullable,
    COALESCE(column_default, ''),
    COALESCE(character_maximum_length::TEXT, ''),
    COALESCE(numeric_precision::TEXT, ''),
    COALESCE(numeric_scale::TEXT, '')
FROM information_schema.columns
WHERE table_schema = 'public'
AND table_name IN (
    'transactions',
    'predictions',
    'fraud_alerts'
)
ORDER BY table_name, ordinal_position;


-- ==========================================
-- DATABASE CONSTRAINTS
-- ==========================================

SELECT
    'CONSTRAINT',
    table_info.relname,
    constraint_info.conname,
    constraint_info.contype,
    PG_GET_CONSTRAINTDEF(
        constraint_info.oid
    ),
    constraint_info.convalidated
FROM pg_constraint AS constraint_info

JOIN pg_class AS table_info
    ON table_info.oid =
       constraint_info.conrelid

JOIN pg_namespace AS schema_info
    ON schema_info.oid =
       table_info.relnamespace

WHERE schema_info.nspname = 'public'
AND table_info.relname IN (
    'transactions',
    'predictions',
    'fraud_alerts'
)
ORDER BY
    table_info.relname,
    constraint_info.conname;


-- ==========================================
-- INDEX DEFINITIONS
-- ==========================================

SELECT
    'INDEX',
    tablename,
    indexname,
    indexdef
FROM pg_indexes
WHERE schemaname = 'public'
AND tablename IN (
    'transactions',
    'predictions',
    'fraud_alerts'
)
ORDER BY tablename, indexname;


-- ==========================================
-- SEQUENCE INFORMATION
-- ==========================================

SELECT
    'SEQUENCE',
    sequencename,
    start_value,
    increment_by,
    cache_size,
    COALESCE(last_value::TEXT, 'NULL')
FROM pg_sequences
WHERE schemaname = 'public'
ORDER BY sequencename;

SELECT
    'SEQUENCE_STATE',
    'transactions',
    last_value,
    is_called
FROM public.transactions_id_seq;

SELECT
    'SEQUENCE_STATE',
    'predictions',
    last_value,
    is_called
FROM public.predictions_id_seq;

SELECT
    'SEQUENCE_STATE',
    'fraud_alerts',
    last_value,
    is_called
FROM public.fraud_alerts_id_seq;


-- ==========================================
-- INVESTIGATION STATUS
-- ==========================================

SELECT
    'ALERT_STATUS',
    status,
    COUNT(*)
FROM public.fraud_alerts
GROUP BY status
ORDER BY status;


-- ==========================================
-- REFERENTIAL INTEGRITY
-- ==========================================

SELECT
    'ORPHAN_PREDICTIONS',
    COUNT(*)
FROM public.predictions p
LEFT JOIN public.transactions t
    ON p.transaction_id = t.id
WHERE t.id IS NULL;

SELECT
    'ORPHAN_ALERTS',
    COUNT(*)
FROM public.fraud_alerts a
LEFT JOIN public.predictions p
    ON a.prediction_id = p.id
WHERE p.id IS NULL;

COMMIT;
