colima stop
colima start --memory 6 --cpu 4
docker-compose up  --build app erp
docker-compose --profile local-llm up  llm
