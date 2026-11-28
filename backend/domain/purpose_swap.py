"""Swap the retained/exchange purposes of a scored pair before it is attested."""
from fastapi import APIRouter, Depends
from psycopg.types.json import Jsonb

from core.access import allow
from core.db import transaction
from core.errors import DomainError
from domain.inspections import read_inspection
from domain.intake import get_accession

router = APIRouter(tags=["Purpose swap"])
FIELDS = "accession,swapped_by,evidence,swapped_at"


def read_swap(conn, accession):
    return conn.execute(
        f"SELECT {FIELDS} FROM pair_purpose_swaps WHERE accession=%s", (accession,)
    ).fetchone()


def require_unattested(conn, accession):
    # The first attestation seals the original retained/exchange pairing:
    # attestations travel with the original scans and cannot be re-keyed.
    sealed = conn.execute(
        "SELECT 1 FROM pair_attestations WHERE accession=%s LIMIT 1", (accession,)
    ).fetchone()
    if sealed:
        raise DomainError(409, "An attested pairing is sealed and can no longer swap purposes")


def apply_swap(conn, accession, actor_id):
    get_accession(conn, accession, lock=True)
    inspection = read_inspection(conn, accession)
    if read_swap(conn, accession):
        raise DomainError(409, "This pair has already swapped purposes")
    require_unattested(conn, accession)
    evidence = inspection["model_evidence"].get("purpose_swap")
    if not evidence:
        raise DomainError(
            409,
            "Legacy inspection lacks per-fold sheet scores; recompute it against the original reference cards first",
        )
    if not evidence.get("eligible"):
        raise DomainError(409, "Held-out folds and full-sample floors do not permit a purpose swap")
    # A single statement swaps the side labels while sleeves and scan files
    # (with their original recorders) stay attached to the physical sheets.
    conn.execute("""
        UPDATE sheet_views SET side = CASE side WHEN 'retained' THEN 'exchange' ELSE 'retained' END
        WHERE accession=%s
        """, (accession,))
    return conn.execute(f"""
        INSERT INTO pair_purpose_swaps(accession,swapped_by,evidence)
        VALUES (%s,%s,%s) RETURNING {FIELDS}
        """, (accession, actor_id, Jsonb(evidence))).fetchone()


@router.post("/accessions/{accession}/purpose-swap", status_code=201)
def swap_purposes(accession: str, actor=Depends(allow("admin"))):
    with transaction() as conn:
        return apply_swap(conn, accession, actor["id"])


@router.get("/accessions/{accession}/purpose-swap")
def swap_detail(accession: str, _actor=Depends(allow())):
    with transaction() as conn:
        get_accession(conn, accession)
        row = read_swap(conn, accession)
        if row is None:
            raise DomainError(404, "No purpose swap has been recorded for this accession")
        return row
