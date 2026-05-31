#!/bin/bash
echo "Generating Go proto files..."

mkdir -p coordinator/proto

protoc --go_out=coordinator/proto --go_opt=paths=source_relative \
       --go-grpc_out=coordinator/proto --go-grpc_opt=paths=source_relative \
       proto/fl.proto

echo "Generating Python proto files for aggregator..."
python -m grpc_tools.protoc -Iproto --python_out=aggregator/proto --grpc_python_out=aggregator/proto proto/fl.proto

echo "Generating Python proto files for client..."
python -m grpc_tools.protoc -Iproto --python_out=client/proto --grpc_python_out=client/proto proto/fl.proto

echo "Proto generation complete!"
