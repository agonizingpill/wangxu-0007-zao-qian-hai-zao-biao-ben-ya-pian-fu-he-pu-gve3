CREATE TABLE pair_purpose_swaps (
    accession text PRIMARY KEY REFERENCES pair_inspections(accession),
    swapped_by bigint NOT NULL REFERENCES users(id),
    evidence jsonb NOT NULL,
    swapped_at timestamptz NOT NULL DEFAULT now()
);
