import torch
import io
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'proto'))

import fl_pb2


def model_to_proto(model_dict: dict, version: str = "", task_id: str = "") -> fl_pb2.Model:
    proto_model = fl_pb2.Model()
    proto_model.version = version
    proto_model.task_id = task_id
    proto_model.timestamp = int(torch.cuda.Event(enable_timing=True).elapsed_time() if torch.cuda.is_available() else 0)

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


def proto_to_model(proto_model: fl_pb2.Model) -> dict:
    model_dict = {}

    for proto_tensor in proto_model.tensors:
        buffer = io.BytesIO(proto_tensor.data)
        tensor = torch.load(buffer, weights_only=False)
        model_dict[proto_tensor.name] = tensor

    return model_dict
