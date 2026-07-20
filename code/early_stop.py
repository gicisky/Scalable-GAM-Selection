#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Patience-based early stopping utilities for Sparse-GAM."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class EarlyStopper:
    """Stop after `patience` generations without meaningful best-fitness gain."""
    patience: int = 5
    min_delta: float = 1e-4
    min_generations: int = 5
    enabled: bool = True
    best: float = float("-inf")
    best_generation: int = -1
    wait: int = 0
    history: List[float] = field(default_factory=list)
    stop_generation: Optional[int] = None

    def update(self, generation: int, value: float) -> bool:
        """Return True if search should stop after observing value."""
        self.history.append(float(value))
        if not self.enabled:
            return False
        if value > self.best + self.min_delta:
            self.best = float(value)
            self.best_generation = int(generation)
            self.wait = 0
            return False
        self.wait += 1
        if generation + 1 < self.min_generations:
            return False
        if self.wait >= self.patience:
            self.stop_generation = int(generation)
            return True
        return False

    @property
    def effective_iterations(self) -> int:
        return len(self.history)

    def summary(self) -> dict:
        return {
            "early_stop_enabled": bool(self.enabled),
            "early_stop_patience": int(self.patience),
            "early_stop_min_delta": float(self.min_delta),
            "early_stop_min_generations": int(self.min_generations),
            "early_stopped": self.stop_generation is not None,
            "stop_generation": self.stop_generation,
            "effective_iterations": int(self.effective_iterations),
            "best_generation": int(self.best_generation),
            "best_fitness_seen": float(self.best),
        }
