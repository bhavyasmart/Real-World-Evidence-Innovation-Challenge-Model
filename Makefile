test:        ; PYTHONPATH=src python -m pytest tests/test_core.py tests/test_torch.py -q
test-e2e:    ; PYTHONPATH=src python -m pytest tests/test_end_to_end.py -q
smoke:       ; PYTHONPATH=src python -m kidney_ai.cli make-synthetic --output /tmp/syn && \
               PYTHONPATH=src python -m kidney_ai.cli run --input /tmp/syn --output /tmp/run --config configs/smoke.yaml
docker:      ; docker build --secret id=hf_token,src=$$HOME/.hf_token -t kidney-ai .
