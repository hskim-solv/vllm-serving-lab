.PHONY: test smoke kv sweep sweep-dry table1 tp2 tp2-dry proxy

# fastapi/httpx가 없으면 프록시 테스트만 건너뛴다(하니스·마스킹 규칙 테스트는 항상 돈다).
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

sweep-dry:  # 실행될 명령만 확인 (GPU 없이)
	bash bench/run_sweep.sh --dry-run

table1:  # 예: make table1 DIR=results/table1/20261214-2100
	python3 scripts/summarize.py "$(DIR)/c*.json"

tp2:     # GPU 2장 인스턴스에서 (표5). 한 장이면 TP_LIST=1
	bash bench/run_tp2.sh

tp2-dry: # 실행될 명령만 확인 (GPU 없이)
	bash bench/run_tp2.sh --dry-run

proxy:   # vLLM은 8000에 떠 있다고 가정, 프록시는 8100
	pip install -r requirements-proxy.txt
	python3 scripts/pii_proxy.py --port 8100 --upstream http://127.0.0.1:8000
