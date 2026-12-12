.PHONY: test smoke kv sweep table1

test:
	python3 -m pytest -q tests

smoke:
	python3 scripts/mock_server.py --port 18000 --ttft-ms 60 --itl-ms 8 & \
	PID=$$!; sleep 1; \
	python3 scripts/loadgen.py --base-url http://127.0.0.1:18000 --concurrency 1 16 64 --max-tokens 16 --input-words 32; \
	kill $$PID

kv:
	python3 scripts/kv_calc.py

sweep:   # GPU 인스턴스에서
	bash bench/run_sweep.sh

table1:  # 예: make table1 DIR=results/table1/20261214-2100
	python3 scripts/summarize.py "$(DIR)/c*.json"
