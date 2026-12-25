PY ?= python3
SEEDS ?= 1024-1035
.PHONY: install test demo quick reproduce table
install:
	$(PY) -m pip install -e ".[test]"
test:          ## 20 tests, about 10 seconds, no download
	$(PY) -m pytest -q
demo:          ## watch it grow and prune on made-up patterns
	$(PY) -m senet_p.cli demo
quick:         ## version 1 against its rival on three seeds of digits
	$(PY) -m senet_p.cli run small --seeds 1024-1026
	$(PY) -m senet_p.cli run rigid-34x46 --seeds 1024-1026
	$(PY) -m senet_p.cli compare small rigid-34x46
reproduce:     ## all 192 runs behind the results table
	for d in digits clothing; do for p in small large rigid-34x46 rigid-28x67 rigid-46x54 rigid-58x64 rigid-80x100 rigid-100x70; do $(PY) -m senet_p.cli run $$p --data $$d --seeds $(SEEDS) || exit 1; done; done
table:
	$(PY) results/make_table.py
