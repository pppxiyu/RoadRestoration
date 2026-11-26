"""Verify the frozen choice analyses and render the retained artifacts."""
from pathlib import Path
import hashlib
import importlib
import json
import shutil
import os

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(os.environ.get('ROAD_RESPONSE_EXPERIMENT', ROOT / 'outputs/experiments/decision_response_linear_history_20261118_v2')).resolve()
OUTPUT = ROOT / 'outputs/sections/3-decision_mechanisms'
JOBS = [
    ('choice_model_importance_20261118', 'plot_deletion_bars.py',
     'feature_group_deletion_bars_with_ranges_labeled.png', '01_choice_information_deletion.png'),
]


def _verify_archive():
    manifest = json.loads((EXPERIMENT / 'archive_manifest.json').read_text(encoding='utf8'))
    for relative, expected in manifest['files'].items():
        path = EXPERIMENT / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed archived source: {path}')
    return dict(verified=True, files=len(manifest['files']), scope='Frozen analysis archive and plotting inputs')


def verify():
    from src.analysis.response_choice.pipeline import verify as verify_science
    return verify_science()


def render(output=None):
    verify()
    output = Path(output) if output else OUTPUT
    for folder, script, old_name, new_name in JOBS:
        source = EXPERIMENT / folder
        target = output / 'support' / folder
        target.mkdir(parents=True, exist_ok=True)
        # Plotting only needs these tables. Statistical fitting is not repeated.
        for filename in ['importance_summary.csv', 'deletion_folds.csv', 'probability_change_summary.csv']:
            if (source / filename).exists():
                shutil.copy2(source / filename, target / filename)
        module = importlib.import_module('src.analysis.response_choice.' + (
            'plot_deletion' if folder.startswith('choice_model') else 'plot_probability'))
        module.ROOT = target
        if hasattr(module, 'OUT'):
            module.OUT = target / 'figures'
        module.main()
        report = target / 'RESULTS_CN.md'
        if report.exists():
            report.write_text(report.read_text(encoding='utf8').replace(
                '先运行 python analyze.py，再运行 python plot_and_report.py。模型、原数据与上一版结果均保留。新数据、完整自助系数和复现程序只写入本沙盒目录。',
                '本目录是登记到Results后的绘图支持目录。重画运行 python -m src.analysis.results render decision_response。原始计算脚本和完整自助记录位于 outputs/experiments/decision_response_linear_history_20261118_v2，统计重拟合的依赖见该实验README。'), encoding='utf8')
            manifest_path = target / 'manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text(encoding='utf8'))
                manifest['RESULTS_CN.md'] = hashlib.sha256(report.read_bytes()).hexdigest()
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf8')
        shutil.copy2(target / 'figures' / old_name, output / new_name)
    from src.analysis.response_choice.probability_components import render as render_components
    from src.analysis.response_choice.constant_beta import render as render_constant_beta
    render_components(output)
    render_constant_beta(output)
    return dict(output=str(output), refitted=True, refitted_model='constant_beta')


if __name__ == '__main__':
    render()
