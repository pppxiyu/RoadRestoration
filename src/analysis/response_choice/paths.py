"""Separate immutable inputs from explicitly chosen recomputation outputs."""
import os
from pathlib import Path
REPO=Path(__file__).resolve().parents[3]
EXPERIMENT=Path(os.environ.get('ROAD_RESPONSE_EXPERIMENT',REPO/'outputs/experiments/decision_response_linear_history_20261118_v2')).resolve()
INPUTS=EXPERIMENT/'inputs'
EXPANDED=INPUTS/'expanded'
SELECTED=INPUTS/'selected'
BINNED=INPUTS/'binned'
def work():
    value=os.environ.get('ROAD_RESPONSE_WORK')
    if not value: raise RuntimeError('Use the prepare/refit entry point with an independent output directory')
    path=Path(value).resolve()
    if path==EXPERIMENT or EXPERIMENT in path.parents: raise ValueError('Refitting cannot write inside the frozen experiment')
    return path
