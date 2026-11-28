"""Mount independently operated archive routes."""
from fastapi import APIRouter

from domain import (
    attestations,
    benchmarks,
    exchange,
    inspections,
    intake,
    purpose_swap,
    sleeves,
)

router = APIRouter()
for module in (intake, sleeves, benchmarks, inspections, purpose_swap, attestations, exchange):
    router.include_router(module.router)
