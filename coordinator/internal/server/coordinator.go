package server

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"sync"
	"time"

	pb "federated-learning-coordinator/proto"
	"federated-learning-coordinator/internal/model"
	"federated-learning-coordinator/internal/storage"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
)

const (
	DefaultHeartbeatTimeout = 60 * time.Second
	DefaultMaxClients       = 1000
	DefaultCleanupInterval  = 30 * time.Second

	DefaultMuMin            = 0.001
	DefaultMuMax            = 0.1
	DefaultMuBase           = 0.01
	DefaultAnomalyThreshold = 2.0
)

type CoordinatorServer struct {
	pb.UnimplementedCoordinatorServiceServer
	db                *storage.Database
	minio             *storage.MinIOClient
	aggregatorAddr    string
	mu                sync.Mutex
	heartbeatTimeout  time.Duration
	maxClients        int
	cleanupTicker     *time.Ticker
	stopCleanup       chan struct{}

	fedproxEnabled    bool
	muMin             float64
	muMax             float64
	muBase            float64
	anomalyThreshold  float64
}

func NewCoordinatorServer(db *storage.Database, minio *storage.MinIOClient, aggregatorAddr string) *CoordinatorServer {
	srv := &CoordinatorServer{
		db:               db,
		minio:            minio,
		aggregatorAddr:   aggregatorAddr,
		heartbeatTimeout: DefaultHeartbeatTimeout,
		maxClients:       DefaultMaxClients,
		cleanupTicker:    time.NewTicker(DefaultCleanupInterval),
		stopCleanup:      make(chan struct{}),
		fedproxEnabled:   true,
		muMin:            DefaultMuMin,
		muMax:            DefaultMuMax,
		muBase:           DefaultMuBase,
		anomalyThreshold: DefaultAnomalyThreshold,
	}

	go srv.startClientCleanup()

	return srv
}

func (s *CoordinatorServer) SetHeartbeatTimeout(timeout time.Duration) {
	s.heartbeatTimeout = timeout
}

func (s *CoordinatorServer) SetMaxClients(max int) {
	s.maxClients = max
}

func (s *CoordinatorServer) SetFedProxParams(enabled bool, muMin, muMax, muBase float64) {
	s.fedproxEnabled = enabled
	s.muMin = muMin
	s.muMax = muMax
	s.muBase = muBase
}

func (s *CoordinatorServer) startClientCleanup() {
	for {
		select {
		case <-s.cleanupTicker.C:
			s.cleanupInactiveClients()
		case <-s.stopCleanup:
			s.cleanupTicker.Stop()
			return
		}
	}
}

func (s *CoordinatorServer) cleanupInactiveClients() {
	s.mu.Lock()
	defer s.mu.Unlock()

	ctx := context.Background()
	cutoffTime := time.Now().Add(-s.heartbeatTimeout)

	clients, err := s.db.GetActiveClients()
	if err != nil {
		log.Printf("Failed to get active clients for cleanup: %v", err)
		return
	}

	cleanedCount := 0
	for _, client := range clients {
		if client.LastHeartbeat.Before(cutoffTime) {
			if err := s.db.MarkClientInactive(ctx, client.ID); err != nil {
				log.Printf("Failed to mark client %s inactive: %v", client.ID, err)
			} else {
				cleanedCount++
				log.Printf("Cleaned up inactive client: %s (last heartbeat: %v)", client.ID, client.LastHeartbeat)
			}
		}
	}

	if cleanedCount > 0 {
		log.Printf("Cleanup complete: removed %d inactive clients", cleanedCount)
	}
}

func (s *CoordinatorServer) Stop() {
	close(s.stopCleanup)
}

func (s *CoordinatorServer) RegisterClient(ctx context.Context, req *pb.RegisterClientRequest) (*pb.RegisterClientResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	clientInfo := req.GetClient()
	clientID := clientInfo.GetClientId()

	activeClients, err := s.db.CountActiveClients()
	if err != nil {
		log.Printf("Failed to count active clients: %v", err)
	} else if activeClients >= int64(s.maxClients) {
		log.Printf("Client registration rejected: max clients (%d) reached", s.maxClients)
		return &pb.RegisterClientResponse{
			Success: false,
			Message: fmt.Sprintf("Maximum number of clients (%d) reached. Please try again later.", s.maxClients),
		}, status.Error(codes.ResourceExhausted, "client limit reached")
	}

	existingClient, _ := s.db.GetClient(clientID)
	if existingClient != nil {
		log.Printf("Client re-registered: %s", clientID)
		s.db.UpdateClientHeartbeat(clientID)
		return &pb.RegisterClientResponse{
			Success: true,
			Message: "Client re-registered successfully",
		}, nil
	}

	metadataBytes, _ := json.Marshal(clientInfo.GetMetadata())

	client := &model.Client{
		ID:            clientID,
		Address:       clientInfo.GetAddress(),
		DatasetSize:   int(clientInfo.GetDataset_size()),
		Metadata:      string(metadataBytes),
		Status:        "active",
		LastHeartbeat: time.Now(),
		CreatedAt:     time.Now(),
		UpdatedAt:     time.Now(),
	}

	dist := clientInfo.GetDataDistribution()
	if dist != nil {
		labelDistBytes, _ := json.Marshal(dist.LabelDistribution)
		featureMeanBytes, _ := json.Marshal(dist.FeatureMean)
		featureStdBytes, _ := json.Marshal(dist.FeatureStd)

		client.LabelDistribution = string(labelDistBytes)
		client.FeatureMean = string(featureMeanBytes)
		client.FeatureStd = string(featureStdBytes)
		client.NonIIDScore = float64(dist.NonIidScore)
		client.NumClasses = int(dist.NumClasses)

		client.ProximalMu = s.calculateMuForClient(dist.NonIidScore)
	}

	if err := s.db.RegisterClient(client); err != nil {
		return &pb.RegisterClientResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to register client: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	log.Printf("Client registered: %s (active: %d/%d, non-iid: %.2f, mu: %.4f)",
		clientID, activeClients+1, s.maxClients, client.NonIIDScore, client.ProximalMu)

	go s.triggerDistributionAnalysis()

	return &pb.RegisterClientResponse{
		Success: true,
		Message: "Client registered successfully",
	}, nil
}

func (s *CoordinatorServer) calculateMuForClient(nonIIDScore float32) float64 {
	if !s.fedproxEnabled {
		return 0.0
	}

	score := float64(nonIIDScore)
	mu := s.muBase + score*(s.muMax-s.muBase)

	if mu < s.muMin {
		mu = s.muMin
	}
	if mu > s.muMax {
		mu = s.muMax
	}

	return mu
}

func (s *CoordinatorServer) triggerDistributionAnalysis() {
	s.mu.Lock()
	defer s.mu.Unlock()

	ctx := context.Background()
	clients, err := s.db.GetAllActiveClientsWithDistribution()
	if err != nil || len(clients) < 2 {
		return
	}

	allDists := make([][]float64, 0, len(clients))
	clientIDs := make([]string, 0, len(clients))

	for _, client := range clients {
		if client.LabelDistribution != "" {
			var dist []float64
			if err := json.Unmarshal([]byte(client.LabelDistribution), &dist); err == nil {
				allDists = append(allDists, dist)
				clientIDs = append(clientIDs, client.ID)
			}
		}
	}

	if len(allDists) < 2 {
		return
	}

	meanDist := make([]float64, len(allDists[0]))
	for _, dist := range allDists {
		for i, v := range dist {
			meanDist[i] += v
		}
	}
	for i := range meanDist {
		meanDist[i] /= float64(len(allDists))
	}

	anomalyScores := make([]float64, len(allDists))
	for i, dist := range allDists {
		anomalyScores[i] = s.calculateAnomalyScore(dist, meanDist)
	}

	meanScore := 0.0
	for _, score := range anomalyScores {
		meanScore += score
	}
	meanScore /= float64(len(anomalyScores))

	stdScore := 0.0
	for _, score := range anomalyScores {
		stdScore += math.Pow(score-meanScore, 2)
	}
	stdScore = math.Sqrt(stdScore / float64(len(anomalyScores)))

	for i, clientID := range clientIDs {
		isAnomaly := false
		if stdScore > 0 {
			zScore := (anomalyScores[i] - meanScore) / stdScore
			isAnomaly = zScore > s.anomalyThreshold
		}

		s.db.UpdateClientAnomalyScore(ctx, clientID, anomalyScores[i], isAnomaly)

		client, _ := s.db.GetClient(clientID)
		if client != nil {
			newMu := s.calculateMuForClient(float32(client.NonIIDScore) + float32(anomalyScores[i])*0.5)
			s.db.UpdateClientMu(ctx, clientID, newMu)
		}
	}

	log.Printf("Distribution analysis complete: analyzed %d clients, anomaly threshold: %.2f",
		len(clientIDs), s.anomalyThreshold)
}

func (s *CoordinatorServer) calculateAnomalyScore(dist, meanDist []float64) float64 {
	if len(dist) != len(meanDist) {
		return 0.0
	}

	klDiv := 0.0
	jsDiv := 0.0
	euclidean := 0.0

	m := make([]float64, len(dist))
	for i := range dist {
		m[i] = (dist[i] + meanDist[i]) / 2.0
	}

	for i := range dist {
		if dist[i] > 0 && meanDist[i] > 0 {
			klDiv += dist[i] * math.Log(dist[i]/meanDist[i])
		}
		if dist[i] > 0 && m[i] > 0 {
			jsDiv += 0.5 * dist[i] * math.Log(dist[i]/m[i])
		}
		if meanDist[i] > 0 && m[i] > 0 {
			jsDiv += 0.5 * meanDist[i] * math.Log(meanDist[i]/m[i])
		}
		euclidean += math.Pow(dist[i]-meanDist[i], 2)
	}
	euclidean = math.Sqrt(euclidean)

	return (euclidean + math.Sqrt(jsDiv)) / 2.0
}

func (s *CoordinatorServer) Heartbeat(ctx context.Context, req *pb.HeartbeatRequest) (*pb.HeartbeatResponse, error) {
	clientID := req.GetClientId()

	if err := s.db.UpdateClientHeartbeat(clientID); err != nil {
		return &pb.HeartbeatResponse{
			Active: false,
		}, status.Error(codes.NotFound, "Client not found")
	}

	activeTask, err := s.db.GetActiveTask()
	if err != nil {
		return &pb.HeartbeatResponse{
			Active:      true,
			ShouldTrain: false,
		}, nil
	}

	return &pb.HeartbeatResponse{
		Active:         true,
		CurrentTaskId:  activeTask.ID,
		ExpectedRound:  int32(activeTask.CurrentRound),
		ShouldTrain:    activeTask.Status == "running",
	}, nil
}

func (s *CoordinatorServer) GetGlobalModel(ctx context.Context, req *pb.GetGlobalModelRequest) (*pb.GetGlobalModelResponse, error) {
	taskID := req.GetTaskId()
	clientID := req.GetClientId()

	task, err := s.db.GetTask(taskID)
	if err != nil {
		return &pb.GetGlobalModelResponse{
			Success: false,
			Message: "Task not found",
		}, status.Error(codes.NotFound, "Task not found")
	}

	modelVersion, err := s.db.GetLatestModelVersion(taskID)
	if err != nil {
		return &pb.GetGlobalModelResponse{
			Success: false,
			Message: "No model version found",
		}, status.Error(codes.NotFound, "No model version found")
	}

	modelData, err := s.minio.DownloadModel(ctx, modelVersion.FilePath)
	if err != nil {
		return &pb.GetGlobalModelResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to download model: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	var model pb.Model
	if err := proto.Unmarshal(modelData, &model); err != nil {
		return &pb.GetGlobalModelResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to unmarshal model: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	var hyperparameters map[string]string
	json.Unmarshal([]byte(task.Hyperparameters), &hyperparameters)

	proximalMu := 0.0
	client, _ := s.db.GetClient(clientID)
	if client != nil {
		proximalMu = client.ProximalMu
	}

	fedproxEnabled := "false"
	if s.fedproxEnabled {
		fedproxEnabled = "true"
	}

	return &pb.GetGlobalModelResponse{
		Success:         true,
		Model:           &model,
		Message:         "Model retrieved successfully",
		Hyperparameters: hyperparameters,
		ProximalMu:      float32(proximalMu),
		FedproxEnabled:  fedproxEnabled,
	}, nil
}

func (s *CoordinatorServer) UploadModelUpdate(ctx context.Context, req *pb.UploadModelUpdateRequest) (*pb.UploadModelUpdateResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	taskID := req.GetTaskId()
	clientID := req.GetClientId()
	roundNumber := req.GetRoundNumber()

	modelUpdate := req.GetModelUpdate()
	modelData, err := proto.Marshal(modelUpdate)
	if err != nil {
		return &pb.UploadModelUpdateResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to marshal model: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	objectName := storage.GenerateModelUpdateObjectName(taskID, clientID, int(roundNumber))
	if err := s.minio.UploadModel(ctx, objectName, modelData); err != nil {
		return &pb.UploadModelUpdateResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to upload model: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	update := &model.ModelUpdate{
		TaskID:         taskID,
		ClientID:       clientID,
		RoundNumber:    int(roundNumber),
		SamplesTrained: int(req.GetSamples_trained()),
		Loss:           float64(req.GetLoss()),
		FilePath:       objectName,
		Status:         "received",
		CreatedAt:      time.Now(),
	}

	if err := s.db.CreateModelUpdate(update); err != nil {
		return &pb.UploadModelUpdateResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to record update: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	task, err := s.db.GetTask(taskID)
	if err != nil {
		return &pb.UploadModelUpdateResponse{
			Success: false,
			Message: "Task not found",
		}, status.Error(codes.NotFound, "Task not found")
	}

	count, err := s.db.CountModelUpdatesForRound(taskID, int(roundNumber))
	if err != nil {
		return &pb.UploadModelUpdateResponse{
			Success: true,
			Message: "Update received",
		}, nil
	}

	roundComplete := count >= int64(task.MinClientsPerRound)

	if roundComplete {
		go s.triggerAggregation(taskID, int(roundNumber))
	}

	log.Printf("Received model update from %s for task %s round %d", clientID, taskID, roundNumber)

	return &pb.UploadModelUpdateResponse{
		Success:        true,
		Message:        "Update received successfully",
		Round_complete: roundComplete,
	}, nil
}

func (s *CoordinatorServer) triggerAggregation(taskID string, roundNumber int) {
	log.Printf("Triggering aggregation for task %s round %d", taskID, roundNumber)

	conn, err := grpc.Dial(s.aggregatorAddr, grpc.WithInsecure())
	if err != nil {
		log.Printf("Failed to connect to aggregator: %v", err)
		return
	}
	defer conn.Close()

	client := pb.NewAggregatorServiceClient(conn)

	updates, err := s.db.GetModelUpdatesForRound(taskID, roundNumber)
	if err != nil {
		log.Printf("Failed to get model updates: %v", err)
		return
	}

	var clientUpdates []*pb.Model
	var sampleCounts []int32

	ctx := context.Background()
	for _, update := range updates {
		modelData, err := s.minio.DownloadModel(ctx, update.FilePath)
		if err != nil {
			log.Printf("Failed to download update: %v", err)
			continue
		}

		var model pb.Model
		if err := proto.Unmarshal(modelData, &model); err != nil {
			log.Printf("Failed to unmarshal model: %v", err)
			continue
		}

		clientUpdates = append(clientUpdates, &model)
		sampleCounts = append(sampleCounts, int32(update.SamplesTrained))
	}

	aggReq := &pb.AggregateUpdatesRequest{
		TaskId:                 taskID,
		RoundNumber:            int32(roundNumber),
		ClientUpdates:          clientUpdates,
		SampleCounts:           sampleCounts,
		UseDifferentialPrivacy: true,
		NoiseMultiplier:        1.0,
		UseSecureAggregation:   false,
	}

	resp, err := client.AggregateUpdates(ctx, aggReq)
	if err != nil {
		log.Printf("Aggregation failed: %v", err)
		return
	}

	if !resp.GetSuccess() {
		log.Printf("Aggregation returned error: %s", resp.GetMessage())
		return
	}

	aggModel := resp.GetAggregatedModel()
	aggModelData, _ := proto.Marshal(aggModel)
	newVersion := fmt.Sprintf("round_%d", roundNumber+1)
	objectName := storage.GenerateModelObjectName(taskID, newVersion)

	if err := s.minio.UploadModel(ctx, objectName, aggModelData); err != nil {
		log.Printf("Failed to upload aggregated model: %v", err)
		return
	}

	modelVersion := &model.ModelVersion{
		TaskID:      taskID,
		Version:     newVersion,
		RoundNumber: roundNumber + 1,
		FilePath:    objectName,
		CreatedAt:   time.Now(),
	}

	if err := s.db.CreateModelVersion(modelVersion); err != nil {
		log.Printf("Failed to create model version: %v", err)
		return
	}

	task, _ := s.db.GetTask(taskID)
	task.CurrentRound = roundNumber + 1
	if task.CurrentRound >= task.TotalRounds {
		task.Status = "completed"
		now := time.Now()
		task.CompletedAt = &now
	}
	s.db.UpdateTask(task)

	log.Printf("Aggregation complete for task %s round %d, new round: %d", taskID, roundNumber, task.CurrentRound)
}

func (s *CoordinatorServer) CreateTrainingTask(ctx context.Context, req *pb.CreateTrainingTaskRequest) (*pb.CreateTrainingTaskResponse, error) {
	taskID := fmt.Sprintf("task_%d", time.Now().Unix())

	hyperparameters, _ := json.Marshal(req.GetHyperparameters())

	task := &model.TrainingTask{
		ID:                 taskID,
		Name:               req.GetName(),
		Description:        req.GetDescription(),
		Status:             "running",
		CurrentRound:       1,
		TotalRounds:        int(req.GetTotal_rounds()),
		MinClientsPerRound: int(req.GetMin_clients_per_round()),
		Hyperparameters:    string(hyperparameters),
		CreatedAt:          time.Now(),
		UpdatedAt:          time.Now(),
	}

	if err := s.db.CreateTask(task); err != nil {
		return &pb.CreateTrainingTaskResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to create task: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	initialModel := req.GetInitial_model()
	if initialModel != nil {
		modelData, _ := proto.Marshal(initialModel)
		version := "round_1"
		objectName := storage.GenerateModelObjectName(taskID, version)

		if err := s.minio.UploadModel(ctx, objectName, modelData); err != nil {
			log.Printf("Failed to upload initial model: %v", err)
		} else {
			modelVersion := &model.ModelVersion{
				TaskID:      taskID,
				Version:     version,
				RoundNumber: 1,
				FilePath:    objectName,
				CreatedAt:   time.Now(),
			}
			s.db.CreateModelVersion(modelVersion)
		}
	}

	log.Printf("Created training task: %s", taskID)

	return &pb.CreateTrainingTaskResponse{
		Success: true,
		TaskId:  taskID,
		Message: "Task created successfully",
	}, nil
}

func (s *CoordinatorServer) GetTaskStatus(ctx context.Context, req *pb.GetTaskStatusRequest) (*pb.GetTaskStatusResponse, error) {
	task, err := s.db.GetTask(req.GetTaskId())
	if err != nil {
		return &pb.GetTaskStatusResponse{
			Success: false,
			Message: "Task not found",
		}, status.Error(codes.NotFound, "Task not found")
	}

	clients, _ := s.db.GetActiveClients()

	return &pb.GetTaskStatusResponse{
		Success: true,
		Task: &pb.TaskStatus{
			TaskId:        task.ID,
			Name:          task.Name,
			Status:        task.Status,
			CurrentRound:  int32(task.CurrentRound),
			TotalRounds:   int32(task.TotalRounds),
			ActiveClients: int32(len(clients)),
			CreatedAt:     task.CreatedAt.Unix(),
		},
		Message: "Status retrieved",
	}, nil
}

func (s *CoordinatorServer) ListTasks(ctx context.Context, req *pb.ListTasksRequest) (*pb.ListTasksResponse, error) {
	pageSize := int(req.GetPage_size())
	pageNumber := int(req.GetPage_number())

	if pageSize <= 0 {
		pageSize = 10
	}
	if pageNumber <= 0 {
		pageNumber = 1
	}

	tasks, total, err := s.db.ListTasks(pageNumber, pageSize)
	if err != nil {
		return &pb.ListTasksResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to list tasks: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	var taskStatuses []*pb.TaskStatus
	clients, _ := s.db.GetActiveClients()

	for _, task := range tasks {
		taskStatuses = append(taskStatuses, &pb.TaskStatus{
			TaskId:        task.ID,
			Name:          task.Name,
			Status:        task.Status,
			CurrentRound:  int32(task.CurrentRound),
			TotalRounds:   int32(task.TotalRounds),
			ActiveClients: int32(len(clients)),
			CreatedAt:     task.CreatedAt.Unix(),
		})
	}

	return &pb.ListTasksResponse{
		Success:    true,
		Tasks:      taskStatuses,
		TotalCount: int32(total),
		Message:    "Tasks retrieved successfully",
	}, nil
}

func (s *CoordinatorServer) GetClientDistributions(ctx context.Context, req *pb.GetClientDistributionsRequest) (*pb.GetClientDistributionsResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	clients, err := s.db.GetAllActiveClientsWithDistribution()
	if err != nil {
		return &pb.GetClientDistributionsResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to get clients: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	var distributions []*pb.ClientDistributionData
	var overallNonIID float64
	count := 0

	for _, client := range clients {
		distData := &pb.ClientDistributionData{
			ClientId:     client.ID,
			AnomalyScore: float32(client.AnomalyScore),
			IsAnomaly:    client.IsAnomaly,
			ProximalMu:   float32(client.ProximalMu),
		}

		if client.LabelDistribution != "" {
			var labelDist []float32
			if err := json.Unmarshal([]byte(client.LabelDistribution), &labelDist); err == nil {
				distData.Distribution = &pb.DataDistribution{
					LabelDistribution: labelDist,
					NonIidScore:       float32(client.NonIIDScore),
					NumClasses:        int32(client.NumClasses),
					NumSamples:        int32(client.DatasetSize),
				}
				overallNonIID += client.NonIIDScore
				count++
			}
		}

		if client.TSNEEmbedding != "" {
			var tsne []float32
			if err := json.Unmarshal([]byte(client.TSNEEmbedding), &tsne); err == nil {
				distData.TsneEmbedding = tsne
			}
		}

		if client.UMAPEmbedding != "" {
			var umap []float32
			if err := json.Unmarshal([]byte(client.UMAPEmbedding), &umap); err == nil {
				distData.UmapEmbedding = umap
			}
		}

		distributions = append(distributions, distData)
	}

	overallNonIIDScore := 0.0
	if count > 0 {
		overallNonIIDScore = overallNonIID / float64(count)
	}

	log.Printf("Retrieved distributions for %d clients (overall non-iid: %.2f)", len(distributions), overallNonIIDScore)

	return &pb.GetClientDistributionsResponse{
		Success:            true,
		Distributions:      distributions,
		Message:            "Distributions retrieved successfully",
		OverallNonIidScore: float32(overallNonIIDScore),
	}, nil
}

func (s *CoordinatorServer) UpdateClientDistribution(ctx context.Context, req *pb.UpdateClientDistributionRequest) (*pb.UpdateClientDistributionResponse, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	clientID := req.GetClientId()
	dist := req.GetDistribution()

	labelDistBytes, _ := json.Marshal(dist.LabelDistribution)
	featureMeanBytes, _ := json.Marshal(dist.FeatureMean)
	featureStdBytes, _ := json.Marshal(dist.FeatureStd)

	if err := s.db.UpdateClientDistribution(ctx,
		clientID,
		string(labelDistBytes),
		string(featureMeanBytes),
		string(featureStdBytes),
		float64(dist.NonIidScore),
		int(dist.NumClasses),
	); err != nil {
		return &pb.UpdateClientDistributionResponse{
			Success: false,
			Message: fmt.Sprintf("Failed to update distribution: %v", err),
		}, status.Error(codes.Internal, err.Error())
	}

	mu := s.calculateMuForClient(dist.NonIidScore)
	s.db.UpdateClientMu(ctx, clientID, mu)

	go s.triggerDistributionAnalysis()

	log.Printf("Updated distribution for client %s: non-iid=%.2f, mu=%.4f", clientID, dist.NonIidScore, mu)

	return &pb.UpdateClientDistributionResponse{
		Success: true,
		Message: "Distribution updated successfully",
		AssignedMu: float32(mu),
	}, nil
}
