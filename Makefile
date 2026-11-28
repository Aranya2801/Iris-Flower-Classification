.PHONY: install test experiments clean

install:
	pip install -e ".[dev]"

test:
	pytest -q

# all experiments, ~8 min on my laptop (02 is most of it)
experiments:
	python experiments/01_data_audit.py
	python experiments/02_benchmark.py
	python experiments/03_split_luck.py
	python experiments/04_feature_ablation.py
	python experiments/05_learning_curve.py
	python experiments/06_noise_robustness.py
	python experiments/07_conformal.py

clean:
	rm -rf models .pytest_cache
