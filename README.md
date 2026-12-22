# RoadRestoration

Simulation and reinforcement learning for sequential road restoration with endogenous travel demand, congestion, and uncertain damage.

## Repository

- [`data/`](data/) contains Sioux Falls network inputs, demand parameters, and the paper's saved test scenarios.
- [`src/`](src/) contains the restoration environment, decision methods, experiments, and analysis code. `main.py` runs the current daily restoration problem.
- [`outputs/deliverable/`](outputs/deliverable/) contains the accepted Results figures, tables, and their numerical data. Figure folders `1`–`9` correspond to paper Figures 3–11. Each figure's data is in its `data/` folder; table data is stored beside `table.tex`.

## Usage

```bash
python -m pip install -r requirements.txt
python main.py --help
```

To train the current RL configuration:

```bash
python main.py --n 11 --solve rl_s2v_saa64_adaptive --workers 4
```

Saved paper results retain their original experimental settings. Current training defaults are not a substitute for those settings. Full regeneration and source verification additionally require the retained experiment archives, model checkpoints and source records, which are not included in this repository.
