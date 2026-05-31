import yaml
import argparse
import time
import logging
import uuid
import torch

from fl_client import (
    MNISTCNN,
    load_mnist,
    create_client_dataloader,
    create_test_dataloader,
    LocalTrainer,
    FLClient,
    FedProxTrainer,
    DataDistributionAnalyzer
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def run_client(config: dict):
    coordinator_addr = config['coordinator']['address']
    client_id = config['client'].get('id', f"client_{uuid.uuid4().hex[:8]}")
    client_address = config['client']['address']

    batch_size = config['training']['batch_size']
    epochs_per_round = config['training']['epochs_per_round']
    lr = config['training']['learning_rate']
    momentum = config['training']['momentum']

    n_clients = config['data']['n_clients']
    client_index = config['data']['client_index']
    partition_type = config['data']['partition_type']

    use_fedprox = config['training'].get('use_fedprox', True)

    logger.info(f"Starting client {client_id}")

    train_dataset, test_dataset = load_mnist()
    train_loader, dataset_size = create_client_dataloader(
        train_dataset, client_index, n_clients, batch_size, partition_type
    )
    test_loader = create_test_dataloader(test_dataset, batch_size)

    logger.info(f"Client dataset size: {dataset_size}")

    analyzer = DataDistributionAnalyzer(num_classes=10)
    distribution = analyzer.analyze_dataset(train_loader.dataset)
    logger.info(f"Data distribution analyzed: non-iid score = {distribution['non_iid_score']:.4f}")

    model = MNISTCNN()

    if use_fedprox:
        trainer = FedProxTrainer(model, learning_rate=lr, momentum=momentum, proximal_mu=0.01)
        logger.info("Using FedProx trainer with proximal term")
    else:
        trainer = LocalTrainer(model, learning_rate=lr, momentum=momentum)
        logger.info("Using standard FedAvg trainer")

    client = FLClient(coordinator_addr, client_id)

    metadata = {
        "model_type": "MNISTCNN",
        "device": str(trainer.device),
        "partition_type": partition_type,
        "fedprox": str(use_fedprox)
    }
    client.register(client_address, dataset_size, metadata, distribution)

    current_round = 0
    current_task_id = ""
    running = True
    fedprox_enabled_client = use_fedprox

    try:
        while running:
            active, task_id, expected_round, should_train = client.heartbeat(0.0, current_round)

            if not active:
                logger.info("Client not active, waiting...")
                time.sleep(5)
                continue

            if task_id and task_id != current_task_id:
                logger.info(f"New task assigned: {task_id}")
                current_task_id = task_id
                current_round = 0

            if should_train and current_task_id:
                if current_round < expected_round:
                    logger.info(f"Starting training for round {expected_round}")

                    success, global_model, hyperparams, proximal_mu, fedprox_enabled = client.get_global_model(current_task_id)
                    if not success:
                        logger.warning("Failed to get global model")
                        time.sleep(5)
                        continue

                    trainer.set_model_params(global_model)

                    if fedprox_enabled and isinstance(trainer, FedProxTrainer):
                        trainer.set_global_params(global_model)
                        trainer.set_proximal_mu(proximal_mu)
                        fedprox_enabled_client = True
                        logger.info(f"FedProx enabled with μ = {proximal_mu:.6f}")

                    if 'learning_rate' in hyperparams:
                        trainer.set_learning_rate(float(hyperparams['learning_rate']))

                    model_params, loss, samples_trained = trainer.train(
                        train_loader, epochs_per_round, verbose=True
                    )

                    test_loss, accuracy = trainer.evaluate(test_loader)

                    success, round_complete = client.upload_model_update(
                        current_task_id,
                        expected_round,
                        model_params,
                        samples_trained,
                        loss
                    )

                    if success:
                        current_round = expected_round
                        logger.info(f"Round {expected_round} complete - Loss: {loss:.4f}, Acc: {accuracy:.2f}%")

            time.sleep(2)

    except KeyboardInterrupt:
        logger.info("Client stopped by user")
    finally:
        client.close()


def create_task(config: dict, name: str, description: str, rounds: int, min_clients: int):
    coordinator_addr = config['coordinator']['address']
    client_id = f"admin_{uuid.uuid4().hex[:8]}"

    client = FLClient(coordinator_addr, client_id)

    initial_model = MNISTCNN()
    initial_params = {name: param.clone() for name, param in initial_model.state_dict().items()}

    hyperparameters = {
        "learning_rate": "0.01",
        "batch_size": "32",
        "model_type": "MNISTCNN"
    }

    success, task_id = client.create_training_task(
        name=name,
        description=description,
        total_rounds=rounds,
        min_clients_per_round=min_clients,
        hyperparameters=hyperparameters,
        initial_model=initial_params
    )

    if success:
        print(f"Task created successfully! Task ID: {task_id}")
    else:
        print("Failed to create task")

    client.close()


def main():
    parser = argparse.ArgumentParser(description='Federated Learning Client')
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--create-task', action='store_true', help='Create a new training task')
    parser.add_argument('--task-name', type=str, default='MNIST Training', help='Task name')
    parser.add_argument('--task-desc', type=str, default='Federated learning on MNIST', help='Task description')
    parser.add_argument('--rounds', type=int, default=10, help='Number of training rounds')
    parser.add_argument('--min-clients', type=int, default=2, help='Minimum clients per round')

    args = parser.parse_args()

    config = load_config(args.config)

    if args.create_task:
        create_task(config, args.task_name, args.task_desc, args.rounds, args.min_clients)
    else:
        run_client(config)


if __name__ == '__main__':
    main()
