"""Run the analytic three-ball crossing with and without a six-second launch delay."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "city"))
from crossing import Junction, N, R, body_probe


def compare(delay):
    reference, traced = Junction(delay, False), Junction(delay, True)
    for i in range(N):
        expected = reference.frame(i)
        actual = traced.frame(i)
        if actual is None:
            if expected is not None and expected.y >= -R:
                raise ValueError(f"Missed arrival at sample {i}")
        elif expected is None or any(abs(a - b) > 1e-8 for a, b in
                                     [(actual.x, expected.x), (actual.y, expected.y)]):
            raise ValueError(f"Incoming centers diverge at sample {i}")
        if bool(reference.turn) != bool(traced.turn):
            raise ValueError(f"Contact order diverges at sample {i}")
    if traced.turn:
        for axis in ("vx", "vy"):
            if abs(getattr(reference.turn, axis) - getattr(traced.turn, axis)) > 1e-8:
                raise ValueError("Outgoing velocities diverge")
    if bool(traced.turn) != (delay == 0):
        raise ValueError("Intervention did not have the expected effect")
    print(f"\nLaunch delay {delay} s    |    {N} camera requests")
    for event in traced.trace:
        if event["event"] == "query":
            print(f"  {event['at']:5.2f} s    query triggered by {event['root']}")
        elif event["event"] == "BC":
            print(f"  {event['at']:5.2f} s    earlier B/C contact recovered at {event['resolved_at']:.2f} s")
        else:
            print(f"  {event['at']:5.2f} s    A/B impact")
    if traced.turn is None:
        print("             no A/B impact")
    print(f"  Integrated ticks for B and C     full {reference.b_ticks + reference.c_ticks}"
          f"    traced {traced.b_ticks + traced.c_ticks}")
    print(f"  Traced incoming pose evaluations {traced.samples}")
    print("  Visible centers and turn event agree with the 120 Hz control.")


if __name__ == "__main__":
    for delay in (0, 6):
        compare(delay)
    body = body_probe(0, True)["trace"]
    if body[0]["root"] != "body" or not math.isclose(body[0]["at"], 17.2):
        raise ValueError("Expected a body query at 17.2 s")
    print(f"\nWith camera queries off, A requests B at {body[0]['at']:.2f} s.")
