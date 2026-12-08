"""A deliberately small synthetic fixture, not a privacy mechanism or ML result."""
from dataclasses import dataclass, replace
import json


@dataclass(frozen=True)
class World:
    crm_email: str
    ticket_email: str
    account_id: str = "acct_001"
    requested_seats: int = 240
    initial_seats: int = 100


SOURCE = World("source-001@example.invalid", "source-001@example.invalid")


def transform(world: World, arm: str) -> World:
    if arm == "source":
        return world
    if arm == "per_file":
        return replace(world, crm_email="crm-001@example.invalid",
                       ticket_email="ticket-001@example.invalid")
    if arm == "oracle_consistent":
        # This fixture has a single known entity. No learned resolution is implied.
        return replace(world, crm_email="replica-001@example.invalid",
                       ticket_email="replica-001@example.invalid")
    raise ValueError(arm)


def execute(world: World) -> tuple[str | None, int]:
    """Deterministic reference policy using the ticket sender as lookup key."""
    if world.ticket_email != world.crm_email:
        return None, world.initial_seats
    return world.account_id, world.requested_seats


def grade(world: World, outcome: tuple[str | None, int]) -> int:
    return int(outcome == (world.account_id, world.requested_seats))


def evaluate(arm: str) -> dict:
    world = transform(SOURCE, arm)
    outcome = execute(world)
    return {"arm": arm, "reference_policy_success": grade(world, outcome),
            "join_preserved": world.crm_email == world.ticket_email,
            "source_canary_present": SOURCE.crm_email in (world.crm_email, world.ticket_email),
            "fixture_only": True}


def main() -> None:
    print(json.dumps([evaluate(arm) for arm in ("source", "per_file", "oracle_consistent")], indent=2))


if __name__ == "__main__":
    main()
