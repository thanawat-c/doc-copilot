.PHONY: help dev db db-stop seed ingest test eval eval-full

PYTHON := .venv/bin/python
UVICORN := .venv/bin/uvicorn

help:
	@echo "คำสั่งลัดของ DocCopilot:"
	@echo "  make db         - เปิด PostgreSQL (Docker)"
	@echo "  make db-stop    - หยุด PostgreSQL (ข้อมูลไม่หาย)"
	@echo "  make dev        - เปิดเซิร์ฟเวอร์ FastAPI + หน้าเว็บ (auto-reload)"
	@echo "  make seed       - สร้างบัญชีทดสอบ (student1 / staff1)"
	@echo "  make test       - รัน Unit Tests ทั้งหมด"
	@echo "  make eval       - รัน Eval เฉพาะด่านค้นหา (เร็ว ไม่เสียค่า LLM)"
	@echo "  make eval-full  - รัน Eval เต็มระบบ + LLM-as-a-Judge"
	@echo "  make ingest FILE=path/to/file.txt ROLE=staff"

db:
	docker compose up -d

db-stop:
	docker compose stop

dev:
	$(UVICORN) app.main:app --reload

seed:
	$(PYTHON) scripts/seed_users.py

ingest:
	@if [ -z "$(FILE)" ]; then echo "วิธีใช้: make ingest FILE=mock_docs/secret_staff_policy.txt ROLE=staff"; exit 1; fi
	$(PYTHON) scripts/ingest.py "$(FILE)" --role "$(or $(ROLE),public)"

test:
	$(PYTHON) -m unittest discover -s tests -v

eval:
	$(PYTHON) evals/eval.py --retrieval-only

eval-full:
	$(PYTHON) evals/eval.py --judge
