 
import argparse

from config import CROSS_DIM
from run_dataset import evaluate, train_source

ORDER = ['ucf2sht', 'sht2ucf', 'ucf2xd', 'xd2ucf', 'sht2xd', 'xd2sht']

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', default='all', choices=ORDER + ['all'])
    args = parser.parse_args()

    sources, results = {}, {}
    for key in (ORDER if args.exp == 'all' else [args.exp]):
        src, tgt = key.split('2')
        print(f'\n===== {src.upper()} -> {tgt.upper()} =====')
        if src not in sources:
            sources[src] = train_source(src, CROSS_DIM)
        results[key] = (evaluate(sources[src], tgt, False, CROSS_DIM),
                        evaluate(sources[src], tgt, True, CROSS_DIM))

    print(f"\n{'Experiment':<10}{'Src AUC':>9}{'AUC':>9}{'Src AP':>9}{'AP':>9}")
    for key, (base, ours) in results.items():
        print(f"{key:<10}{base['auc']:>9.4f}{ours['auc']:>9.4f}"
              f"{base['ap']:>9.4f}{ours['ap']:>9.4f}")
    row = [f"{results[k][1]['auc']:.4f}" if k in results else '--' for k in ORDER]
    print('\nLaTeX row (AUC):\n\\textbf{Ours} & ' + ' & '.join(row) + ' \\\\')
