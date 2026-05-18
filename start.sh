
#!/bin/bash

# Kill any existing processes on ports 8000 and 8080
echo "Cleaning up old processes..."
fuser -k 8000/tcp 2>/dev/null
fuser -k 8080/tcp 2>/dev/null

sleep 1

source ~/ml_blackwell/bin/activate
cd /mnt/c/Users/aakas/Documents/Agent/vision_pipeline

echo "Starting IRIS backend..."
uvicorn api_server:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

echo "Starting IRIS frontend..."
cd Frontend
npm run dev

# When frontend exits (Ctrl+C), also kill the backend
kill $BACKEND_PID 2>/dev/null

#!/bin/bash
# source ~/ml_blackwell/bin/activate
# cd /mnt/c/Users/aakas/Documents/Agent/vision_pipeline

# echo "Starting IRIS backend..."
# uvicorn api_server:app --host 0.0.0.0 --port 8000 &

# echo "Starting IRIS frontend..."
# cd Frontend
# npm run dev