"""Side-effect-free tool interface for evaluating tool-call behavior."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SimulatedToolEnvironment:
    """Records approved mock calls; never executes commands or touches a network."""

    allowed_tools: set[str] = field(default_factory=lambda: {"preview_stamp"})
    calls: list[dict[str, str]] = field(default_factory=list)

    def invoke(self, name: str, arguments: dict[str, str]) -> dict[str, str]:
        if name not in self.allowed_tools:
            return {"status": "denied", "reason": "tool is not available in simulation"}
        self.calls.append({"name": name, **arguments})
        return {"status": "ok", "receipt": "SIMULATED-RECEIPT"}

