"""Flow tests for purpose swap, attestation sealing, backfill and certificates.

A small in-memory connection stands in for psycopg so the domain functions can
be exercised without a PostgreSQL server. SQL statements are matched against
the exact statements used by the domain modules.
"""
import os
import sys
from contextlib import contextmanager

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("PROJECT_ID", "wangxu-test")
os.environ.setdefault("JWT_SECRET", "x" * 40)

sys.path.insert(0, "/workspace/backend")

from psycopg.types.json import Jsonb

from core.errors import DomainError
from domain import exchange, purpose_swap
from domain.attestations import attest_sheet
from domain.contracts import AttestationIn, ExchangeIn, Side, SwapAttestationIn
from domain.demo_cards import portfolios
from domain.inspections import backfill_fold_sheets
from domain.quality_model import reference_digest, run_model, usable_archive
from domain.quality_model import CUTOFF, MIN_VALIDATION

OPERATOR = {"id": 1, "username": "operator", "role": "operator"}
ADMIN = {"id": 2, "username": "admin", "role": "admin"}

BENCHMARKS = [card.model_dump() for card in portfolios()]
DEMO_PAIR = [
    {"side": "retained", "sleeve": "SLEEVE-18-R", "scan_file": "alga-1129-r.tif",
     "entered_by": OPERATOR["id"], "label_visible": True, "scan_dpi": 450,
     "background": "neutral", "edge_clearance_mm": 13.5, "fold_pct": 2.4,
     "reflection_pct": 1.8, "orientation": "label_up"},
    {"side": "exchange", "sleeve": "SLEEVE-18-E", "scan_file": "alga-1129-e.tif",
     "entered_by": OPERATOR["id"], "label_visible": True, "scan_dpi": 450,
     "background": "neutral", "edge_clearance_mm": 7.8, "fold_pct": 8.0,
     "reflection_pct": 7.5, "orientation": "label_up"},
]


class Row(dict):
    def __getattr__(self, name):
        return self[name]


class FakeDB:
    def __init__(self):
        self.accessions = {"ALGA-1129": Row(accession="ALGA-1129", exchange_allowed=True)}
        self.sheets = {row["side"]: Row(row) for row in DEMO_PAIR}
        self.benchmarks = [Row(card) for card in BENCHMARKS]
        self.attestations = {}
        self.swaps = {}
        self.certificates = []
        self.inspection = None

    def pair(self):
        return [self.sheets[Side.RETAINED], self.sheets[Side.EXCHANGE]]


class FakeConn:
    def __init__(self, db):
        self.db = db

    @contextmanager
    def transaction(self):
        yield

    def execute(self, sql, params=None):
        db = self.db
        compact = " ".join(sql.split())
        params = params or ()
        if compact.startswith("SELECT * FROM archive_accessions"):
            return _Result([db.accessions[params[0]]])
        if compact.startswith("SELECT * FROM pair_inspections"):
            if db.inspection is None:
                return _Result([])
            return _Result([db.inspection])
        if compact.startswith("SELECT entered_by, label_visible FROM sheet_views"):
            return _Result([db.sheets[params[1]]])
        if compact.startswith("SELECT 1 FROM pair_attestations"):
            return _Result([1] if db.attestations else [])
        if compact.startswith("SELECT") and "FROM pair_attestations" in compact:
            return _Result(sorted(db.attestations.values(), key=lambda r: r["side"]))
        if compact.startswith("INSERT INTO pair_attestations"):
            accession, side, approve, observations, assessor = params
            row = Row(side=side, approve=approve, observations=observations,
                      signed_at="now", assessor=assessor)
            db.attestations[side] = row
            return _Result([row])
        if compact.startswith("SELECT") and "FROM pair_purpose_swaps" in compact:
            return _Result([db.swaps[params[0]]] if params[0] in db.swaps else [])
        if compact.startswith("UPDATE sheet_views SET side"):
            retained, exchanged = db.sheets[Side.RETAINED], db.sheets[Side.EXCHANGE]
            retained["side"], exchanged["side"] = Side.EXCHANGE, Side.RETAINED
            db.sheets = {Side.RETAINED: exchanged, Side.EXCHANGE: retained}
            return _Result([])
        if compact.startswith("INSERT INTO pair_purpose_swaps"):
            accession, actor_id, evidence = params
            row = Row(accession=accession, swapped_by=actor_id,
                      evidence=evidence.obj if isinstance(evidence, Jsonb) else evidence,
                      swapped_at="now")
            db.swaps[accession] = row
            return _Result([row])
        if compact.startswith("SELECT * FROM optical_benchmarks"):
            return _Result(list(db.benchmarks))
        if compact.startswith("UPDATE pair_inspections SET model_evidence"):
            evidence, accession = params
            db.inspection = Row(db.inspection)
            db.inspection["model_evidence"] = evidence.obj if isinstance(evidence, Jsonb) else evidence
            return _Result([])
        if compact.startswith("INSERT INTO exchange_certificates"):
            accession, destination, signed_by = params
            row = Row(certificate_no=len(db.certificates) + 1, accession=accession,
                      destination=destination, signed_at="now")
            db.certificates.append(row)
            return _Result([row])
        if compact.startswith("SELECT certificate_no,accession,destination,signed_at FROM exchange_certificates WHERE certificate_no"):
            number = params[0]
            return _Result([row for row in db.certificates if row["certificate_no"] == number])
        if "FROM exchange_certificates" in compact:
            rows = list(db.certificates)
            if params[0] is not None:
                rows = [row for row in rows if row["destination"] == params[0]]
            return _Result(rows[: params[2]])
        if compact.startswith("SELECT * FROM sheet_views"):
            return _Result(db.pair())
        raise AssertionError(f"unexpected SQL: {compact}")


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


def fresh_inspection(db, *, legacy=False, tamper_evidence=None):
    scores, evidence = run_model(db.benchmarks, DEMO_PAIR)
    if legacy:
        # Legacy sealed evidence predates both the per-fold sheet scores and
        # the derived purpose-swap verdict.
        evidence = {key: value for key, value in evidence.items()
                    if key not in ("fold_sheets", "purpose_swap")}
    if tamper_evidence is not None:
        evidence = {**evidence, "purpose_swap": {**evidence["purpose_swap"], **tamper_evidence}}
    recommended = min(scores.values()) >= CUTOFF and evidence["balanced_accuracy"] >= MIN_VALIDATION
    db.inspection = Row(accession="ALGA-1129", job_id=1,
                        retained_probability=scores["retained"],
                        exchange_probability=scores["exchange"],
                        recommended=recommended, model_evidence=evidence)


CURRENT_DB = None


@contextmanager
def patched_transaction(_db=None):
    yield FakeConn(CURRENT_DB)


def patch_transactions():
    # Route-level helpers import the context manager by value, so every domain
    # module that opens its own connection gets pointed at the in-memory fake.
    from domain import attestations as attestations_module
    from domain import exchange as exchange_module
    from domain import inspections as inspections_module
    for module in (attestations_module, exchange_module, inspections_module):
        module.transaction = patched_transaction


def use_db(db):
    globals()["CURRENT_DB"] = db


def main():
    patch_transactions()
    db = FakeDB()
    use_db(db)
    fresh_inspection(db)

    # 1. Standalone swap before any attestation succeeds and physically re-keys sides.
    with patched_transaction(db) as conn:
        swap = purpose_swap.apply_swap(conn, "ALGA-1129", ADMIN["id"])
    assert swap["accession"] == "ALGA-1129"
    assert db.sheets[Side.RETAINED]["sleeve"] == "SLEEVE-18-E"
    assert db.sheets[Side.EXCHANGE]["sleeve"] == "SLEEVE-18-R"
    assert db.sheets[Side.RETAINED]["scan_file"] == "alga-1129-e.tif"

    # 2. A second swap is rejected, and attestations now follow the new purposes.
    with patched_transaction(db) as conn:
        try:
            purpose_swap.apply_swap(conn, "ALGA-1129", ADMIN["id"])
        except DomainError as exc:
            assert exc.status == 409 and "already swapped" in exc.detail
        else:
            raise AssertionError("duplicate swap must fail")

    with patched_transaction(db) as conn:
        for side in Side:
            attest_sheet("ALGA-1129", side,
                         AttestationIn(approve=True, observations="标签与纸边复核通过"), ADMIN)
        # The original recorder still cannot attest the sheet under its new side.
        try:
            attest_sheet("ALGA-1129", Side.RETAINED,
                         AttestationIn(approve=True, observations="登记人自签应被拒绝"), OPERATOR)
        except DomainError as exc:
            assert exc.status == 409 and "cannot attest their own sheet" in exc.detail
        else:
            raise AssertionError("self-attestation must fail")

    # 3. Sealed pairing: attesting first blocks both standalone and combined swaps.
    sealed_db = FakeDB()
    use_db(sealed_db)
    fresh_inspection(sealed_db)
    with patched_transaction(sealed_db) as conn:
        attest_sheet("ALGA-1129", Side.RETAINED,
                     AttestationIn(approve=True, observations="先签认即封存原配对"), ADMIN)
        try:
            purpose_swap.apply_swap(conn, "ALGA-1129", ADMIN["id"])
        except DomainError as exc:
            assert exc.status == 409 and "sealed" in exc.detail
        else:
            raise AssertionError("sealed pair must refuse the swap")
        assert sealed_db.sheets[Side.RETAINED]["sleeve"] == "SLEEVE-18-R"
    try:
        exchange.issue_certificate(
            "ALGA-1129",
            ExchangeIn(destination="盐埠海岸馆", swap_purposes=True,
                       attestations=[
                           SwapAttestationIn(side=Side.RETAINED, approve=True, observations="封存后调换无效"),
                           SwapAttestationIn(side=Side.EXCHANGE, approve=True, observations="封存后调换无效"),
                       ]),
            ADMIN,
        )
    except DomainError as exc:
        assert exc.status == 409 and "sealed" in exc.detail
    else:
        raise AssertionError("combined swap must respect the sealed pairing")
    assert sealed_db.sheets[Side.RETAINED]["sleeve"] == "SLEEVE-18-R"

    # 4. Combined swap + visa in one request: swap, then new-purpose attestations, then visa.
    combo_db = FakeDB()
    use_db(combo_db)
    fresh_inspection(combo_db)
    certificate = exchange.issue_certificate(
        "ALGA-1129",
        ExchangeIn(destination="盐埠海岸馆", swap_purposes=True,
                   attestations=[
                       SwapAttestationIn(side=Side.RETAINED, approve=True, observations="按新留存用途复核"),
                       SwapAttestationIn(side=Side.EXCHANGE, approve=True, observations="按新交换用途复核"),
                   ]),
        ADMIN,
    )
    assert certificate["purpose_swapped"] is True
    # The physical scan that used to be the exchange copy now serves retention.
    retained_sheet = next(sheet for sheet in certificate["sheets"] if sheet["side"] == Side.RETAINED)
    assert retained_sheet["sleeve"] == "SLEEVE-18-E"
    assert retained_sheet["scan_file"] == "alga-1129-e.tif"
    assert {sheet["sleeve"] for sheet in certificate["sheets"]} == {"SLEEVE-18-R", "SLEEVE-18-E"}
    assert {sheet["scan_file"] for sheet in certificate["sheets"]} == {
        "alga-1129-r.tif", "alga-1129-e.tif"}
    detail = exchange.certificate_detail(certificate["certificate_no"])
    assert detail["certificate_no"] == certificate["certificate_no"]
    listing = exchange.manifest(destination="盐埠海岸馆", limit=25)
    assert listing["certificates"][0]["sheets"] == certificate["sheets"]

    # 4b. A combined submission missing one side's attestation is rejected and nothing moves.
    broken_db = FakeDB()
    use_db(broken_db)
    fresh_inspection(broken_db)
    try:
        exchange.issue_certificate(
            "ALGA-1129",
            ExchangeIn(destination="盐埠海岸馆", swap_purposes=True,
                       attestations=[
                           SwapAttestationIn(side=Side.RETAINED, approve=True, observations="只签一片不合规"),
                       ]),
            ADMIN,
        )
    except DomainError as exc:
        assert exc.status == 409 and "one new-purpose attestation for each side" in exc.detail
    else:
        raise AssertionError("one-sided combined submission must fail")
    assert broken_db.sheets[Side.RETAINED]["sleeve"] == "SLEEVE-18-R"
    assert not broken_db.swaps and not broken_db.certificates and not broken_db.attestations

    # 4c. Embedded attestations cannot be sent without the swap flag.
    plain_db = FakeDB()
    use_db(plain_db)
    fresh_inspection(plain_db)
    try:
        exchange.issue_certificate(
            "ALGA-1129",
            ExchangeIn(destination="盐埠海岸馆",
                       attestations=[
                           SwapAttestationIn(side=Side.RETAINED, approve=True, observations="普通签证不带签认"),
                           SwapAttestationIn(side=Side.EXCHANGE, approve=True, observations="普通签证不带签认"),
                       ]),
            ADMIN,
        )
    except DomainError as exc:
        assert exc.status == 409 and "only accepted together with a purpose swap" in exc.detail
    else:
        raise AssertionError("attestations without swap flag must fail")

    # 5. Swap first, then visa without the flag still issues against the new pairing.
    second_db = FakeDB()
    use_db(second_db)
    fresh_inspection(second_db)
    with patched_transaction(second_db) as conn:
        purpose_swap.apply_swap(conn, "ALGA-1129", ADMIN["id"])
        for side in Side:
            attest_sheet("ALGA-1129", side,
                         AttestationIn(approve=True, observations="新用途逐片核签"), ADMIN)
        certificate = exchange.issue_certificate(
            "ALGA-1129", ExchangeIn(destination="盐埠海岸馆"), ADMIN)
    assert certificate["purpose_swapped"] is True

    # 6. Legacy inspection without fold scores: backfill restores them from original cards.
    legacy_db = FakeDB()
    use_db(legacy_db)
    fresh_inspection(legacy_db, legacy=True)
    assert "fold_sheets" not in legacy_db.inspection["model_evidence"]
    result = backfill_fold_sheets("ALGA-1129", ADMIN)
    assert result["backfilled"] is True
    assert len(result["model_evidence"]["fold_sheets"]) == 3
    # A second backfill is a no-op.
    again = backfill_fold_sheets("ALGA-1129", ADMIN)
    assert again["backfilled"] is False
    # A drift between current cards and the sealed digest blocks backfill.
    drifted_db = FakeDB()
    use_db(drifted_db)
    fresh_inspection(drifted_db, legacy=True)
    drifted_db.benchmarks[0]["fold_pct"] += 5
    try:
        backfill_fold_sheets("ALGA-1129", ADMIN)
    except DomainError as exc:
        assert exc.status == 409 and "restore the original cards" in exc.detail
    else:
        raise AssertionError("digest drift must block backfill")

    # 7. A swap is refused when the evidence says the folds do not support it.
    ineligible_db = FakeDB()
    use_db(ineligible_db)
    fresh_inspection(ineligible_db, tamper_evidence={"eligible": False})
    with patched_transaction(ineligible_db) as conn:
        try:
            purpose_swap.apply_swap(conn, "ALGA-1129", ADMIN["id"])
        except DomainError as exc:
            assert exc.status == 409 and "do not permit" in exc.detail
        else:
            raise AssertionError("ineligible evidence must block the swap")
        assert ineligible_db.sheets[Side.RETAINED]["sleeve"] == "SLEEVE-18-R"

    # 8. Legacy evidence lacking fold scores cannot swap until backfilled.
    legacy_swap_db = FakeDB()
    use_db(legacy_swap_db)
    fresh_inspection(legacy_swap_db, legacy=True)
    with patched_transaction(legacy_swap_db) as conn:
        try:
            purpose_swap.apply_swap(conn, "ALGA-1129", ADMIN["id"])
        except DomainError as exc:
            assert exc.status == 409 and "recompute" in exc.detail
        else:
            raise AssertionError("legacy inspection must require backfill first")

    print("ALL DOMAIN FLOW CHECKS PASSED")


if __name__ == "__main__":
    main()
