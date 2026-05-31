import grpc
import sys
import os
import io
import torch
import time
from typing import Dict, Optional, Tuple
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'proto'))

import fl_pb2
import fl_pb2_grpc

logger = logging.getLogger(__name__)


class FLClient:
    def __init__(self, coordinator_address: str, client_id: str):
        self.coordinator_address = coordinator_address
        self.client_id = client_id
        self.channel = None
        self.stub = None
        self._connect()

    def _connect(self):
        self.channel = grpc.insecure_channel(self.coordinator_address)
        self.stub = fl_pb2_grpc.CoordinatorServiceStub(self.channel)
        logger.info(f"Connected to coordinator at {self.coordinator_address}")

    def close(self):
        if self.channel:
            self.channel.close()

    def register(self, address: str, dataset_size: int,
                 metadata: Dict[str, str] = None,
                 distribution: Dict = None) -> bool:
        try:
            metadata = metadata or {}
            client_info = fl_pb2.ClientInfo(
                client_id=self.client_id,
                address=address,
                dataset_size=dataset_size,
                metadata=metadata
            )

            if distribution:
                dist_pb = fl_pb2.DataDistribution(
                    label_distribution=distribution.get('label_distribution', []),
                    feature_mean=distribution.get('feature_mean', []),
                    feature_std=distribution.get('feature_std', []),
                    non_iid_score=distribution.get('non_iid_score', 0.0),
                    num_classes=distribution.get('num_classes', 10),
                    num_samples=distribution.get('num_samples', 0)
                )
                client_info.data_distribution.CopyFrom(dist_pb)

            request = fl_pb2.RegisterClientRequest(client=client_info)
            response = self.stub.RegisterClient(request)

            if response.success:
                logger.info(f"Client {self.client_id} registered successfully")
            else:
                logger.warning(f"Registration failed: {response.message}")

            return response.success
        except grpc.RpcError as e:
            logger.error(f"RPC error during registration: {e}")
            return False

    def heartbeat(self, current_loss: float = 0.0, current_round: int = 0) -> Tuple[bool, str, int, bool]:
        try:
            request = fl_pb2.HeartbeatRequest(
                client_id=self.client_id,
                current_loss=current_loss,
                current_round=current_round
            )
            response = self.stub.Heartbeat(request)

            return (
                response.active,
                response.current_task_id,
                response.expected_round,
                response.should_train
            )
        except grpc.RpcError as e:
            logger.error(f"RPC error during heartbeat: {e}")
            return False, "", 0, False

    def get_global_model(self, task_id: str) -> Tuple[bool, Optional[Dict], Dict, float, bool]:
        try:
            request = fl_pb2.GetGlobalModelRequest(
                client_id=self.client_id,
                task_id=task_id
            )
            response = self.stub.GetGlobalModel(request)

            if not response.success:
                logger.warning(f"Failed to get model: {response.message}")
                return False, None, {}, 0.0, False

            model_dict = self._proto_to_model(response.model)
            hyperparams = dict(response.hyperparameters)
            proximal_mu = response.proximal_mu
            fedprox_enabled = response.fedprox_enabled == "true"

            logger.info(f"Retrieved global model for task {task_id}, mu={proximal_mu:.4f}, fedprox={fedprox_enabled}")
            return True, model_dict, hyperparams, proximal_mu, fedprox_enabled

        except grpc.RpcError as e:
            logger.error(f"RPC error getting model: {e}")
            return False, None, {}, 0.0, False

    def update_client_distribution(self, task_id: str, distribution: Dict) -> Tuple[bool, float]:
        try:
            dist_pb = fl_pb2.DataDistribution(
                label_distribution=distribution.get('label_distribution', []),
                feature_mean=distribution.get('feature_mean', []),
                feature_std=distribution.get('feature_std', []),
                non_iid_score=distribution.get('non_iid_score', 0.0),
                num_classes=distribution.get('num_classes', 10),
                num_samples=distribution.get('num_samples', 0)
            )

            request = fl_pb2.UpdateClientDistributionRequest(
                client_id=self.client_id,
                task_id=task_id,
                distribution=dist_pb
            )
            response = self.stub.UpdateClientDistribution(request)

            if response.success:
                logger.info(f"Distribution updated, assigned mu={response.assigned_mu:.4f}")
            else:
                logger.warning(f"Failed to update distribution: {response.message}")

            return response.success, response.assigned_mu

        except grpc.RpcError as e:
            logger.error(f"RPC error updating distribution: {e}")
            return False, 0.0

    def get_client_distributions(self, task_id: str, include_anomaly: bool = True) -> Tuple[bool, Optional[list], float]:
        try:
            request = fl_pb2.GetClientDistributionsRequest(
                task_id=task_id,
                include_anomaly_scores=include_anomaly
            )
            response = self.stub.GetClientDistributions(request)

            if not response.success:
                logger.warning(f"Failed to get distributions: {response.message}")
                return False, None, 0.0

            distributions = []
            for dist_data in response.distributions:
                dist_dict = {
                    "client_id": dist_data.client_id,
                    "anomaly_score": dist_data.anomaly_score,
                    "is_anomaly": dist_data.is_anomaly,
                    "proximal_mu": dist_data.proximal_mu,
                    "tsne_embedding": list(dist_data.tsne_embedding),
                    "umap_embedding": list(dist_data.umap_embedding)
                }
                if dist_data.distribution:
                    dist_dict["distribution"] = {
                        "label_distribution": list(dist_data.distribution.label_distribution),
                        "non_iid_score": dist_data.distribution.non_iid_score,
                        "num_samples": dist_data.distribution.num_samples
                    }
                distributions.append(dist_dict)

            logger.info(f"Retrieved {len(distributions)} client distributions")
            return True, distributions, response.overall_non_iid_score

        except grpc.RpcError as e:
            logger.error(f"RPC error getting distributions: {e}")
            return False, None, 0.0

    def upload_model_update(self,
                            task_id: str,
                            round_number: int,
                            model_params: Dict[str, torch.Tensor],
                            samples_trained: int,
                            loss: float) -> Tuple[bool, bool]:
        try:
            proto_model = self._model_to_proto(model_params, "", task_id)
            request = fl_pb2.UploadModelUpdateRequest(
                client_id=self.client_id,
                task_id=task_id,
                round_number=round_number,
                model_update=proto_model,
                samples_trained=samples_trained,
                loss=loss
            )
            response = self.stub.UploadModelUpdate(request)

            if response.success:
                logger.info(f"Model update uploaded successfully for round {round_number}")
            else:
                logger.warning(f"Upload failed: {response.message}")

            return response.success, response.round_complete

        except grpc.RpcError as e:
            logger.error(f"RPC error uploading update: {e}")
            return False, False

    def create_training_task(self,
                             name: str,
                             description: str,
                             total_rounds: int,
                             min_clients_per_round: int,
                             hyperparameters: Dict[str, str] = None,
                             initial_model: Dict[str, torch.Tensor] = None) -> Tuple[bool, str]:
        try:
            hyperparameters = hyperparameters or {}
            proto_initial_model = None
            if initial_model:
                proto_initial_model = self._model_to_proto(initial_model, "round_1", "")

            request = fl_pb2.CreateTrainingTaskRequest(
                name=name,
                description=description,
                total_rounds=total_rounds,
                min_clients_per_round=min_clients_per_round,
                hyperparameters=hyperparameters,
                initial_model=proto_initial_model
            )
            response = self.stub.CreateTrainingTask(request)

            if response.success:
                logger.info(f"Task created: {response.task_id}")
            else:
                logger.warning(f"Task creation failed: {response.message}")

            return response.success, response.task_id

        except grpc.RpcError as e:
            logger.error(f"RPC error creating task: {e}")
            return False, ""

    def get_task_status(self, task_id: str) -> Tuple[bool, Optional[Dict]]:
        try:
            request = fl_pb2.GetTaskStatusRequest(task_id=task_id)
            response = self.stub.GetTaskStatus(request)

            if not response.success:
                return False, None

            task_info = {
                "task_id": response.task.task_id,
                "name": response.task.name,
                "status": response.task.status,
                "current_round": response.task.current_round,
                "total_rounds": response.task.total_rounds,
                "active_clients": response.task.active_clients,
                "latest_loss": response.task.latest_loss,
                "created_at": response.task.created_at
            }

            return True, task_info

        except grpc.RpcError as e:
            logger.error(f"RPC error getting task status: {e}")
            return False, None

    def list_tasks(self, page_size: int = 10, page_number: int = 1) -> Tuple[bool, Optional[list], int]:
        try:
            request = fl_pb2.ListTasksRequest(
                page_size=page_size,
                page_number=page_number
            )
            response = self.stub.ListTasks(request)

            if not response.success:
                return False, None, 0

            tasks = []
            for task in response.tasks:
                task_info = {
                    "task_id": task.task_id,
                    "name": task.name,
                    "status": task.status,
                    "current_round": task.current_round,
                    "total_rounds": task.total_rounds,
                    "active_clients": task.active_clients,
                    "latest_loss": task.latest_loss,
                    "created_at": task.created_at
                }
                tasks.append(task_info)

            return True, tasks, response.total_count

        except grpc.RpcError as e:
            logger.error(f"RPC error listing tasks: {e}")
            return False, None, 0

    def _model_to_proto(self, model_dict: Dict[str, torch.Tensor], version: str, task_id: str) -> fl_pb2.Model:
        proto_model = fl_pb2.Model()
        proto_model.version = version
        proto_model.task_id = task_id
        proto_model.client_id = self.client_id
        proto_model.timestamp = int(time.time())

        for name, tensor in model_dict.items():
            proto_tensor = proto_model.tensors.add()
            proto_tensor.name = name

            tensor_cpu = tensor.cpu()
            buffer = io.BytesIO()
            torch.save(tensor_cpu, buffer)
            proto_tensor.data = buffer.getvalue()

            proto_tensor.shape.extend(list(tensor.shape))
            proto_tensor.dtype = str(tensor.dtype)

        return proto_model

    def _proto_to_model(self, proto_model: fl_pb2.Model) -> Dict[str, torch.Tensor]:
        model_dict = {}

        for proto_tensor in proto_model.tensors:
            buffer = io.BytesIO(proto_tensor.data)
            tensor = torch.load(buffer, weights_only=False)
            model_dict[proto_tensor.name] = tensor

        return model_dict
