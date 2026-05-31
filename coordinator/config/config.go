package config

import "github.com/spf13/viper"

type Config struct {
	Server   ServerConfig
	DB     DBConfig
	MinIO  MinIOConfig
	Aggregator AggregatorConfig
}

type ServerConfig struct {
	Port             string
	Host             string
	MaxClients       int
	HeartbeatTimeout int
}

type DBConfig struct {
	Host     string
	Port     string
	User     string
	Password string
	DBName   string
	SSLMode  string
}

type MinIOConfig struct {
	Endpoint  string
	AccessKey string
	SecretKey string
	UseSSL    bool
	Bucket    string
}

type AggregatorConfig struct {
	Address string
}

func Load() (*Config, error) {
	viper.SetConfigName("config")
	viper.SetConfigType("yaml")
	viper.AddConfigPath("./config")
	viper.AddConfigPath(".")
	viper.AutomaticEnv()

	viper.SetDefault("server.port", "50051")
	viper.SetDefault("server.host", "0.0.0.0")
	viper.SetDefault("server.max_clients", 1000)
	viper.SetDefault("server.heartbeat_timeout", 60)
	viper.SetDefault("db.host", "localhost")
	viper.SetDefault("db.port", "5432")
	viper.SetDefault("db.user", "postgres")
	viper.SetDefault("db.password", "postgres")
	viper.SetDefault("db.dbname", "fl_coordinator")
	viper.SetDefault("db.sslmode", "disable")
	viper.SetDefault("minio.endpoint", "localhost:9000")
	viper.SetDefault("minio.accesskey", "minioadmin")
	viper.SetDefault("minio.secretkey", "minioadmin")
	viper.SetDefault("minio.usessl", false)
	viper.SetDefault("minio.bucket", "fl-models")
	viper.SetDefault("aggregator.address", "localhost:50052")

	if err := viper.ReadInConfig(); err != nil {
	}

	var cfg := &Config{
		Server: ServerConfig{
			Port: viper.GetString("server.port"),
			Host: viper.GetString("server.host"),
		},
		DB: DBConfig{
			Host:     viper.GetString("db.host"),
			Port:     viper.GetString("db.port"),
			User:     viper.GetString("db.user"),
			Password: viper.GetString("db.password"),
			DBName:   viper.GetString("db.dbname"),
			SSLMode:  viper.GetString("db.sslmode"),
		},
		MinIO: MinIOConfig{
			Endpoint:  viper.GetString("minio.endpoint"),
			AccessKey: viper.GetString("minio.accesskey"),
			SecretKey: viper.GetString("minio.secretkey"),
			UseSSL:    viper.GetBool("minio.usessl"),
			Bucket:    viper.GetString("minio.bucket"),
		},
		Aggregator: AggregatorConfig{
			Address: viper.GetString("aggregator.address"),
		},
	}

	return cfg, nil
}
