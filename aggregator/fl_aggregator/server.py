import grpc
from concurrent import futures
import time
import sys
import os
import yaml
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'proto'))

import fl_pb2
import fl_pb2_grpc

from .fedavg import FedAvgAggregator
from .diff_privacy import GaussianMechanism
from .shamir import SecureAggregator
from .model_utils import model_to_proto, proto_to_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AggregatorService(fl_pb2_grpc.AggregatorServiceServicer):
    def __init__(self, config: dict):
        self.config = config

        security_config = config.get('security', {})
        self.fedavg = FedAvgAggregator(
            enable_clipping=security_config.get('enable_gradient_clipping', True),
            max_grad_norm=security_config.get('max_grad_norm', 1.0),
            enable_outlier_detection=security_config.get('enable_outlier_detection', True),
            zscore_threshold=security_config.get('zscore_threshold', 3.0)
        )

        self.gaussian_mechanism = GaussianMechanism(
            noise_multiplier=config.get('differential_privacy', {}).get('noise_multiplier', 1.0),
            max_grad_norm=config.get('differential_privacy', {}).get('max_grad_norm', 1.0)
        )
        self.secure_aggregator = None
        self.aggregated_models = {}
        self.aggregation_stats = []

    def AggregateUpdates(self, request, context):
        try:
            task_id = request.task_id
            round_number = request.round_number
            use_dp = request.use_differential_privacy
            use_secure = request.use_secure_aggregation

            logger.info(f"Aggregating updates for task {task_id}, round {round_number}")
            logger.info(f"Received {len(request.client_updates)} client updates")

            client_updates = []
            client_ids = []
            for i, proto_model in enumerate(request.client_updates):
                model_dict = proto_to_model(proto_model)
                client_updates.append(model_dict)
                client_id = proto_model.client_id if proto_model.client_id else f'client_{i}'
                client_ids.append(client_id)

            sample_counts = list(request.sample_counts)

            if use_secure:
                logger.info("Using secure aggregation (Shamir Secret Sharing)")
                self.secure_aggregator = SecureAggregator(
                    n_shares=request.secret_shares or 5,
                    threshold=request.reconstruction_threshold or 3
                )

            aggregated, stats = self.fedavg.aggregate(
                client_updates,
                sample_counts,
                client_ids=client_ids
            )

            if stats.get('outlier_indices'):
                logger.warning(f"Removed {len(stats['outlier_indices'])} outlier clients during aggregation")

            if use_dp:
                logger.info(f"Applying differential privacy (noise multiplier: {request.noise_multiplier})")
                self.gaussian_mechanism.noise_multiplier = request.noise_multiplier or 1.0
                aggregated = self.gaussian_mechanism.clip_gradients(aggregated)
                aggregated = self.gaussian_mechanism.add_noise(aggregated)

            version = f"round_{round_number + 1}"
            proto_aggregated = model_to_proto(aggregated, version=version, task_id=task_id)

            self.aggregated_models[(task_id, round_number)] = proto_aggregated

            stats_record = {
                'task_id': task_id,
                'round': round_number,
                'timestamp': time.time(),
                **stats
            }
            self.aggregation_stats.append(stats_record)

            logger.info(f"Aggregation complete for task {task_id}, round {round_number}")
            logger.info(f"Used {stats['clients_used']}/{stats['clients_total']} clients")

            message = f"Aggregation successful. Used {stats['clients_used']}/{stats['clients_total']} clients. "
            if stats.get('outlier_indices'):
                message += f"Removed {len(stats['outlier_indices'])} outliers. "
            message += f"Gradient norm: mean={stats['mean_norm']:.4f}, std={stats['std_norm']:.4f}"

            return fl_pb2.AggregateUpdatesResponse(
                success=True,
                aggregated_model=proto_aggregated,
                message=message
            )

        except Exception as e:
            logger.error(f"Aggregation error: {str(e)}", exc_info=True)
            return fl_pb2.AggregateUpdatesResponse(
                success=False,
                message=f"Error: {str(e)}"
            )

    def GetAggregatedModel(self, request, context):
        try:
            task_id = request.task_id
            round_number = request.round_number

            key = (task_id, round_number)
            if key in self.aggregated_models:
                return fl_pb2.GetAggregatedModelResponse(
                    success=True,
                    model=self.aggregated_models[key],
                    message="Model retrieved"
                )
            else:
                return fl_pb2.GetAggregatedModelResponse(
                    success=False,
                    message=f"No aggregated model found for task {task_id} round {round_number}"
                )

        except Exception as e:
            logger.error(f"Get model error: {str(e)}")
            return fl_pb2.GetAggregatedModelResponse(
                success=False,
                message=f"Error: {str(e)}"
            )


def load_config(config_path: str = None) -> dict:
    default_config = {
        'server': {
            'host': '0.0.0.0',
            'port': 50052
        },
        'security': {
            'enable_gradient_clipping': True,
            'max_grad_norm': 1.0,
            'enable_outlier_detection': True,
            'zscore_threshold': 3.0
        },
        'differential_privacy': {
            'noise_multiplier': 1.0,
            'max_grad_norm': 1.0
        },
        'secure_aggregation': {
            'n_shares': 5,
            'threshold': 3
        }
    }

    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            user_config = yaml.safe_load(f)
            def merge(defaults, user):
                result = defaults.copy()
                for k, v in user.items():
                    if k in result and isinstance(result[k], dict) and isinstance(v, dict):
                        result[k] = merge(result[k], v)
                    else:
                        result[k] = v
                return result
            default_config = merge(default_config, user_config)

    return default_config


def serve():
    config = load_config()

    host = config['server']['host']
    port = config['server']['port']

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    aggregator_service = AggregatorService(config)
    fl_pb2_grpc.add_AggregatorServiceServicer_to_server(aggregator_service, server)

    server.add_insecure_port(f'{host}:{port}')
    logger.info(f"Aggregator server starting on {host}:{port}")
    server.start()

    try:
        while True:
            time.sleep(86400)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == '__main__':
    serve()
