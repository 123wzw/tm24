package main

import (
	"fmt"
	"log"
	"net"
	"time"

	"federated-learning-coordinator/config"
	pb "federated-learning-coordinator/proto"
	"federated-learning-coordinator/internal/server"
	"federated-learning-coordinator/internal/storage"
	"google.golang.org/grpc"
)

func main() {
	cfg, err := config.Load()
	if err != nil {
		log.Printf("Warning loading config: %v", err)
	}

	db, err := storage.NewDatabase(&cfg.DB)
	if err != nil {
		log.Printf("Warning connecting to database: %v", err)
	}

	minioClient, err := storage.NewMinIOClient(&cfg.MinIO)
	if err != nil {
		log.Printf("Warning connecting to MinIO: %v", err)
	}

	lis, err := net.Listen("tcp", fmt.Sprintf("%s:%s", cfg.Server.Host, cfg.Server.Port))
	if err != nil {
		log.Fatalf("Failed to listen: %v", err)
	}

	s := grpc.NewServer()
	coordinatorServer := server.NewCoordinatorServer(db, minioClient, cfg.Aggregator.Address)

	if cfg.Server.HeartbeatTimeout > 0 {
		coordinatorServer.SetHeartbeatTimeout(time.Duration(cfg.Server.HeartbeatTimeout) * time.Second)
	}
	if cfg.Server.MaxClients > 0 {
		coordinatorServer.SetMaxClients(cfg.Server.MaxClients)
	}

	pb.RegisterCoordinatorServiceServer(s, coordinatorServer)

	log.Printf("Coordinator server starting on %s:%s", cfg.Server.Host, cfg.Server.Port)
	log.Printf("Configuration: max_clients=%d, heartbeat_timeout=%ds",
		cfg.Server.MaxClients, cfg.Server.HeartbeatTimeout)
	log.Printf("Connecting to aggregator at %s", cfg.Aggregator.Address)

	if err := s.Serve(lis); err != nil {
		log.Fatalf("Failed to serve: %v", err)
	}
}
