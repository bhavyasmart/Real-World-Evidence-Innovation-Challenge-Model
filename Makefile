export PYTHONPATH := src
STUDY ?= kidney

install:      ; pip install -r requirements.txt
test:         ; python -m pytest -q
demo:         ; bash scripts/demo.sh $(STUDY)
inspect:      ; python -m rwe.cli inspect $(PATH_TO_DATA)
run:          ; python -m rwe.cli --study $(STUDY) run --sources configs/sources.yaml --simulate
docker-build: ; docker build -t rwe .
