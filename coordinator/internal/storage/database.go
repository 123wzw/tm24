package storage

import (
	"context"
	"fmt"
	"time"

	"federated-learning-coordinator/config"
	"federated-learning-coordinator/internal/model"
	"log"

	"gorm.io/driver/postgres"
	"gorm.io/gorm"
)

type Database struct {
	db *gorm.DB
}

func NewDatabase(cfg *config.DBConfig) (*Database, error) {
	dsn := fmt.Sprintf(
		"host=%s port=%s user=%s password=%s dbname=%s sslmode=%s",
		cfg.Host, cfg.Port, cfg.User, cfg.Password, cfg.DBName, cfg.SSLMode,
	)

	db, err := gorm.Open(postgres.Open(dsn), &gorm.Config{})
	if err != nil {
		return nil, err
	}

	err = db.AutoMigrate(
		&model.Client{},
		&model.TrainingTask{},
		&model.ModelVersion{},
		&model.ModelUpdate{},
	)
	if err != nil {
		log.Printf("AutoMigrate warning: %v", err)
	}

	return &Database{db: db}, nil
}

func (d *Database) DB() *gorm.DB {
	return d.db
}

func (d *Database) RegisterClient(client *model.Client) error {
	return d.db.Create(client).Error
}

func (d *Database) UpdateClientHeartbeat(clientID string) error {
	return d.db.Model(&model.Client{}).
		Where("id = ?", clientID).
		Updates(map[string]interface{}{
			"last_heartbeat": gorm.Expr("NOW()"),
			"status":         "active",
		}).Error
}

func (d *Database) GetClient(clientID string) (*model.Client, error) {
	var client model.Client
	err := d.db.Where("id = ?", clientID).First(&client).Error
	if err != nil {
		return nil, err
	}
	return &client, nil
}

func (d *Database) GetActiveClients() ([]model.Client, error) {
	var clients []model.Client
	err := d.db.Where("status = ?", "active").Find(&clients).Error
	return clients, err
}

func (d *Database) CountActiveClients() (int64, error) {
	var count int64
	err := d.db.Model(&model.Client{}).Where("status = ?", "active").Count(&count).Error
	return count, err
}

func (d *Database) MarkClientInactive(ctx context.Context, clientID string) error {
	return d.db.Model(&model.Client{}).
		Where("id = ?", clientID).
		Updates(map[string]interface{}{
			"status":     "inactive",
			"updated_at": time.Now(),
		}).Error
}

func (d *Database) UpdateClientDistribution(ctx context.Context,
	clientID string,
	labelDist string,
	featureMean string,
	featureStd string,
	nonIIDScore float64,
	numClasses int) error {
	return d.db.Model(&model.Client{}).
		Where("id = ?", clientID).
		Updates(map[string]interface{}{
			"label_distribution": labelDist,
			"feature_mean":       featureMean,
			"feature_std":        featureStd,
			"non_iid_score":      nonIIDScore,
			"num_classes":        numClasses,
			"updated_at":         time.Now(),
		}).Error
}

func (d *Database) UpdateClientMu(ctx context.Context, clientID string, mu float64) error {
	return d.db.Model(&model.Client{}).
		Where("id = ?", clientID).
		Updates(map[string]interface{}{
			"proximal_mu": mu,
			"updated_at":  time.Now(),
		}).Error
}

func (d *Database) UpdateClientAnomalyScore(ctx context.Context,
	clientID string,
	anomalyScore float64,
	isAnomaly bool) error {
	return d.db.Model(&model.Client{}).
		Where("id = ?", clientID).
		Updates(map[string]interface{}{
			"anomaly_score": anomalyScore,
			"is_anomaly":    isAnomaly,
			"updated_at":    time.Now(),
		}).Error
}

func (d *Database) UpdateClientEmbeddings(ctx context.Context,
	clientID string,
	tsne string,
	umap string) error {
	return d.db.Model(&model.Client{}).
		Where("id = ?", clientID).
		Updates(map[string]interface{}{
			"tsne_embedding": tsne,
			"umap_embedding": umap,
			"updated_at":     time.Now(),
		}).Error
}

func (d *Database) GetAllActiveClientsWithDistribution() ([]model.Client, error) {
	var clients []model.Client
	err := d.db.Where("status = ? AND label_distribution IS NOT NULL", "active").
		Find(&clients).Error
	return clients, err
}

func (d *Database) CreateTask(task *model.TrainingTask) error {
	return d.db.Create(task).Error
}

func (d *Database) GetTask(taskID string) (*model.TrainingTask, error) {
	var task model.TrainingTask
	err := d.db.Where("id = ?", taskID).First(&task).Error
	if err != nil {
		return nil, err
	}
	return &task, nil
}

func (d *Database) UpdateTask(task *model.TrainingTask) error {
	return d.db.Save(task).Error
}

func (d *Database) ListTasks(page, pageSize int) ([]model.TrainingTask, int64, error) {
	var tasks []model.TrainingTask
	var total int64

	offset := (page - 1) * pageSize

	err := d.db.Model(&model.TrainingTask{}).Count(&total).Error
	if err != nil {
		return nil, 0, err
	}

	err = d.db.Order("created_at DESC").Limit(pageSize).Offset(offset).Find(&tasks).Error
	return tasks, total, err
}

func (d *Database) GetActiveTask() (*model.TrainingTask, error) {
	var task model.TrainingTask
	err := d.db.Where("status IN ?", []string{"running", "pending"}).
		Order("created_at DESC").
		First(&task).Error
	if err != nil {
		return nil, err
	}
	return &task, nil
}

func (d *Database) CreateModelVersion(version *model.ModelVersion) error {
	return d.db.Create(version).Error
}

func (d *Database) GetLatestModelVersion(taskID string) (*model.ModelVersion, error) {
	var version model.ModelVersion
	err := d.db.Where("task_id = ?", taskID).
		Order("round_number DESC").
		First(&version).Error
	if err != nil {
		return nil, err
	}
	return &version, nil
}

func (d *Database) CreateModelUpdate(update *model.ModelUpdate) error {
	return d.db.Create(update).Error
}

func (d *Database) GetModelUpdatesForRound(taskID string, roundNumber int) ([]model.ModelUpdate, error) {
	var updates []model.ModelUpdate
	err := d.db.Where("task_id = ? AND round_number = ? AND status = ?", taskID, roundNumber, "received").
		Find(&updates).Error
	return updates, err
}

func (d *Database) CountModelUpdatesForRound(taskID string, roundNumber int) (int64, error) {
	var count int64
	err := d.db.Model(&model.ModelUpdate{}).
		Where("task_id = ? AND round_number = ? AND status = ?", taskID, roundNumber, "received").
		Count(&count).Error
	return count, err
}
