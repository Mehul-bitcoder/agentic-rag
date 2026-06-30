### for flushing redis

docker exec -it agentic-redis redis-cli FLUSHDB

### for starting server

uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

### for products ingestion

python scripts/run_ingestion.py --suffix v3 --target products --product-limit -1 --embed-batch-size 512 --upsert-batch-size 200

### for blogs ingestion

python scripts/run_ingestion.py --suffix v3 --target blogs --blog-limit -1 --embed-batch-size 512 --upsert-batch-size 200
