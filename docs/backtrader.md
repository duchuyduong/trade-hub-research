# Optional Backtrader comparison

The MIT distribution writes ordinary JSON through [export_plan](../trade_hub/trading/comparison.py). The separate [consumer](../interop/run_comparison.py) uses only Backtrader and the standard library. It is distributed as first-party source in the Git checkout and excluded from the project wheel and sdist. Neither process imports the other. The core environment has no Backtrader dependency.

The [project](https://github.com/mementum/backtrader) ships GPL version 3, with wheel metadata declaring GPLv3 or later. The [GNU FAQ on separate programs](https://www.gnu.org/licenses/gpl-faq.html#MereAggregation) discusses communication and functional coupling. Keep these programs separate. Distributing a combined derivative would require GPL-compatible terms and applicable notices and corresponding source obligations. Review any redistribution independently. No third-party source or binary is supplied.

From a checkout with the core environment active, use an isolated interpreter for the comparison. The pinned wheel needs no other packages.

```sh
work=$(mktemp -d)
python -m trade_hub.trading.comparison "$work/plan.json"
python -m venv "$work/optional"
echo 'backtrader==1.9.78.123 --hash=sha256:9a07a516b0de9155539a35c56e9404d8711dd7020b3d37b30495e83e1b9d5dfd' > "$work/optional.txt"
"$work/optional/bin/python" -m pip install --only-binary=:all: --require-hashes -r "$work/optional.txt"
"$work/optional/bin/python" interop/check_comparison.py "$work/plan.json"
"$work/optional/bin/python" interop/run_comparison.py "$work/plan.json" "$work/results.json" --cash 109 --clip 4
```

Each input has ordered session dates, raw open/high/low/close/volume arrays by ID, a strategy specification and targets computed only on the signal prefix through each decision. Supply action-free histories for this comparison. Market orders execute at the next available open under [Backtrader conventions](https://www.backtrader.com/docu/order-creation-execution/order-creation-execution/). The artificial case sets opens equal to closes and entry equal to the decision mark. Compare the final three equity marks with [the three-engine test](../tests_research/test_execution.py). These paths share input assumptions. Agreement cannot establish signal validity.

Use --fee and --slippage as decimal rates and --limit as a nonnegative fractional offset from the decision close. The optional clip is whole shares per order per bar subject to volume. Daily timestamps label sessions, not actual exchange times. Notifications show cumulative fills. Inspect orders, trades, daily cash and positions. Integer sizing, intrabar limits, bar-bounded slippage, margin checks, partial fills and order sequencing can all diverge from exact post-cost weights. No corporate-action, locate or financing parity is assumed.
