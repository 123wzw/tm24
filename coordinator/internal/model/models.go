package model

import (
	"time"
)

type Client struct {
	ID          string    `gorm:"primaryKey"`
	Address     string    `gorm:"size:255"`
	DatasetSize int
	Metadata    string    `gorm:"type:text"`
	Status      string    `gorm:"size:50"`
	LastHeartbeat time.Time
	CreatedAt   time.Time
	UpdatedAt   time.Time
	LabelDistribution string `gorm:"type:text"`
	FeatureMean    string `gorm:"type:text"`
	FeatureStd     string `gorm:"type:text"`
	NonIIDScore    float64
	NumClasses     int
	ProximalMu     float64
	AnomalyScore   float64
	IsAnomaly      bool
	TSNEEmbedding  string `gorm:"type:text"`
	UMAPEmbedding  string `gorm:"type:text"`
}

type TrainingTask struct {
	ID          string `gorm:"primaryKey"`
	Name        string `gorm:"size:255"`
	Description string `gorm:"type:text"`
	Status      string `gorm:"size:50"`
	CurrentRound int
	TotalRounds  int
	MinClientsPerRound int
	Hyperparameters string `gorm:"type:text"`
	CreatedAt    time.Time
	UpdatedAt    time.Time
	CompletedAt *time.Time
}

type ModelVersion struct {
	ID        uint `gorm:"primaryKey"`
	TaskID    string `gorm:"size:255;index"`
	Version   string `gorm:"size:50"`
	RoundNumber int
	FilePath  string `gorm:"size:512"`
	Checksum  string `gorm:"size:64"`
	CreatedAt time.Time
}

type ModelUpdate struct {
	ID        uint `gorm:"primaryKey"`
	TaskID    string `gorm:"size:255;index"`
	ClientID  string `gorm:"size:255;index"`
	RoundNumber int
	SamplesTrained int
	Loss      float64
	FilePath  string `gorm:"size:512"`
	Status    string `gorm:"size:50"`
	CreatedAt time.Time
}
