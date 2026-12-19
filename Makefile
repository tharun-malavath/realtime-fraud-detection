export PYTHONPATH=src
.PHONY: install data run quick demo test api stack
install:
	pip install -r requirements.txt
data:
	python scripts/get_data.py
run:            ## full run on the real data (~15 min)
	python -m fraud.pipeline
quick:          ## real data, no weekly retraining (~5 min)
	python -m fraud.pipeline --skip-retrain
demo:           ## no Kaggle account? synthetic data with the same columns (~30 s)
	python -m fraud.synthetic
	python -m fraud.pipeline --raw data/demo --out data/demo_run --train-end 18 --valid-end 22 --stream-days 3
test:
	pytest -q
api:
	uvicorn fraud.api:app --reload
stack:
	docker compose -f deploy/docker-compose.yml up --build
