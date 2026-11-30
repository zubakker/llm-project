# colima stop
# colima start --runtime docker --memory 4 --cpu 4 --disk 10 --vm-type krunkit --mount-type sshfs
# docker-compose up  --build app erp
docker-compose --profile local-llm up  llm
