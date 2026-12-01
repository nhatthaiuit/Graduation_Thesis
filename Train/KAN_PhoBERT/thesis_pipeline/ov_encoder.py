"""OpenVINO inference backend for frozen PhoBERT mean pooling."""
import numpy as np
import torch
from torch import nn


class MeanPool(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids,attention_mask=mask,return_dict=False)[0]
        weights = mask.unsqueeze(-1)
        return (hidden*weights).sum(1)/weights.sum(1).clamp_min(1)


def compile_encoder(assets, length, device):
    import openvino as ov
    from transformers import AutoModel
    core = ov.Core()
    if device not in core.available_devices:
        raise RuntimeError(f'OpenVINO device {device} unavailable. Detected {core.available_devices}')
    folder = assets/'openvino'
    folder.mkdir(exist_ok=True)
    path = folder/f'phobert_mean_{length}.xml'
    if not path.exists():
        encoder = AutoModel.from_pretrained(assets/'phobert-base',local_files_only=True,
                                            attn_implementation='eager').eval()
        wrapper = MeanPool(encoder).eval()
        ids = torch.arange(length,dtype=torch.long).unsqueeze(0)+4
        weights = torch.ones_like(ids)
        converted = ov.convert_model(wrapper,example_input=(ids,weights),
                                     input=[([-1,length],ov.Type.i64),([-1,length],ov.Type.i64)])
        ov.save_model(converted,path,compress_to_fp16=True)
    config = {'PERFORMANCE_HINT':'THROUGHPUT','CACHE_DIR':str(folder/'compiled')}
    if device=='GPU':
        config['INFERENCE_PRECISION_HINT']='f16'
    compiled = core.compile_model(path,device,config)
    return compiled


def infer(compiled,tokens):
    result = compiled([tokens['input_ids'].numpy(),tokens['attention_mask'].numpy()])[0]
    return np.array(result,dtype=np.float32,copy=True)


def infer_batches(compiled, batches):
    import openvino as ov
    if not batches:
        return []
    queue = ov.AsyncInferQueue(compiled,4)
    results = [None]*len(batches)

    def collect(request,index):
        results[index] = np.array(request.get_output_tensor(0).data,dtype=np.float32,copy=True)

    queue.set_callback(collect)
    for index,tokens in enumerate(batches):
        queue.start_async([tokens['input_ids'].numpy(),tokens['attention_mask'].numpy()],userdata=index)
    queue.wait_all()
    return results
