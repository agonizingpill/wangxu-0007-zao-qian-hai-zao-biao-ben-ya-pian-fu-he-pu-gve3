"""Issue an exchange-facility certificate only for a cleared, matching pair."""
from fastapi import APIRouter, Depends, Query

from core.access import allow
from core.db import transaction
from core.errors import DomainError
from domain.attestations import get_attestations, record_attestation
from domain.contracts import ExchangeIn, Side
from domain.inspections import read_inspection
from domain.intake import get_accession
from domain.purpose_swap import apply_swap, read_swap
from domain.sleeves import read_pair

router = APIRouter(tags=["Exchange certificate"])
CERTIFICATE_FIELDS = "certificate_no,accession,destination,signed_at"


def certificate_with_sheets(conn, certificate):
    sheets = read_pair(conn, certificate["accession"])
    return {
        **certificate,
        "purpose_swapped": read_swap(conn, certificate["accession"]) is not None,
        "sheets": [
            {"side": sheet["side"], "sleeve": sheet["sleeve"], "scan_file": sheet["scan_file"]}
            for sheet in sheets
        ],
    }


def _require_two_approval_attestations(attestations):
    if len(attestations) != 2:
        raise DomainError(409, "Separate attestations are required for the retained and exchange sheets")
    if any(not attestation["approve"] for attestation in attestations):
        raise DomainError(409, "Both sheets must have concordant approval")


@router.post("/accessions/{accession}/exchange", status_code=201)
def issue_certificate(accession: str, body: ExchangeIn, actor=Depends(allow("admin"))):
    with transaction() as conn:
        entry = get_accession(conn, accession, lock=True)
        if not entry["exchange_allowed"]:
            raise DomainError(409, "Donor ledger does not permit exchanging the duplicate")
        # Swap and visa are submitted together. Attesting first seals the
        # original pairing, so a swap request arriving with existing
        # attestations is refused inside apply_swap. When the swap is part of
        # this request it runs first, inside this locked transaction, and the
        # embedded attestations are then checked against the new purposes.
        if body.swap_purposes:
            embedded = body.attestations or []
            sides = [item.side for item in embedded]
            if sorted(side.value for side in sides) != ["exchange", "retained"]:
                raise DomainError(
                    409,
                    "A combined swap needs one new-purpose attestation for each side before the visa",
                )
            if any(not item.approve for item in embedded):
                raise DomainError(409, "Both sheets must have concordant approval")
            apply_swap(conn, accession, actor["id"])
            for item in embedded:
                record_attestation(conn, accession, item.side, item, actor)
        elif body.attestations:
            raise DomainError(409, "Attestations are only accepted together with a purpose swap")

        inspection = read_inspection(conn, accession)
        attestations = get_attestations(conn, accession)
        _require_two_approval_attestations(attestations)
        if not inspection["recommended"]:
            raise DomainError(409, "The optical bench did not clear both sheets")
        certificate = conn.execute(f"""
            INSERT INTO exchange_certificates(accession,destination,signed_by) VALUES (%s,%s,%s)
            RETURNING {CERTIFICATE_FIELDS}
            """, (accession, body.destination, actor["id"])).fetchone()
        return certificate_with_sheets(conn, certificate)


@router.get("/exchange/certificates")
def manifest(destination: str | None = None, limit: int = Query(25, ge=1, le=100), _actor=Depends(allow())):
    with transaction() as conn:
        rows = conn.execute(f"""
            SELECT {CERTIFICATE_FIELDS} FROM exchange_certificates WHERE (%s::text IS NULL OR destination=%s)
            ORDER BY certificate_no DESC LIMIT %s
            """, (destination, destination, limit)).fetchall()
        return {"certificates": [certificate_with_sheets(conn, row) for row in rows]}


@router.get("/exchange/certificates/{certificate_no}")
def certificate_detail(certificate_no: int, _actor=Depends(allow())):
    with transaction() as conn:
        row = conn.execute(
            f"SELECT {CERTIFICATE_FIELDS} FROM exchange_certificates WHERE certificate_no=%s",
            (certificate_no,),
        ).fetchone()
        if row is None:
            raise DomainError(404, "Exchange certificate not found")
        return certificate_with_sheets(conn, row)
