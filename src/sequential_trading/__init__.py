"""Finite-horizon optimal acquisition and stopping under latent uncertainty."""
from .model import Contract, Source, LatentModel, binary_model, mix_models
from .solver import ExactSolver, GridSolver, fixed_wait, confidence_rule, immediate, evaluate
from .robust import solve_minimax
