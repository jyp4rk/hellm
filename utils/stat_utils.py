
import torch
import numpy as np
from collections import Counter

@torch.no_grad()
def stat_layer_wise_magnitude_input(dataloader, activation_dict, model, layer_name,prefixed_tokens):
    '''
    top-1/2/3
    median
    '''
    stats = []
    data_num = len(dataloader)
    for i in range(data_num):
        data = dataloader[i][0]
        if prefixed_tokens is not None:
            data = torch.cat([torch.tensor([prefixed_tokens]),data],dim=1)
        with torch.no_grad():
            model(data.to('cuda'))
        num_layers = len(model.model.layers)
        seq_np = np.zeros((5, num_layers))
        for block_index in range(num_layers):
            if layer_name == 'hidden_state':
                entire_name = f'model.layers.{block_index}'
            elif layer_name == 'down_proj':
                entire_name = f'model.layers.{block_index}.mlp.down_proj'
            elif layer_name == 'up_proj':
                entire_name = f'model.layers.{block_index}.mlp.up_proj'
            elif layer_name == 'gate_proj':
                entire_name = f'model.layers.{block_index}.mlp.gate_proj'
            elif layer_name == 'q_proj':
                entire_name = f'model.layers.{block_index}.self_attn.q_proj'
            elif layer_name == 'o_proj':
                entire_name = f'model.layers.{block_index}.self_attn.o_proj'
            else:
                raise NotImplementedError(f"Layer name '{layer_name}' not supported")
            activation_abs = activation_dict[entire_name].abs()
            activation_abs = activation_abs.max(dim=-1).values
            sort_res = torch.sort(activation_abs.flatten(), descending=True)
            seq_np[:3, block_index] = sort_res.values[:3].cpu() # top 1, top 2, top 3
            seq_np[3, block_index] = torch.median(activation_abs).cpu() # median
            seq_np[4, block_index] = torch.min(activation_abs).cpu() # minimum
        stats.append(seq_np)
    return stats

def get_stat_indices():
    '''
    Helper function to get indices for different statistics in the output array.

    Returns:
        dict: Dictionary mapping statistic names to their row indices
    '''
    return {
        'min_1': 0,
        'min_2': 1,
        'min_3': 2,
        'median': 3,
        'top_1': 4,
        'top_2': 5,
        'top_3': 6,
        'top_4': 7,
        'top_5': 8,
        'top_6': 9,
        'top_7': 10,
        'top_8': 11,
        'top_9': 12,
        'top_10': 13
    }

@torch.no_grad()
def stat_layer_wise_magnitude_output(dataloader, activation_dict, model, layer_name,prefixed_tokens):
    '''
    Compute layer-wise statistics of output activation magnitudes.

    Returns array with shape (14, num_layers) containing:
    - Rows 0-2: min 1, min 2, min 3 values
    - Row 3: median value
    - Rows 4-13: top 1 through top 10 values

    Use get_stat_indices() to access specific statistics by name.
    '''
    stats = []
    data_num = len(dataloader)
    for i in range(data_num):
        data = dataloader[i][0]
        if prefixed_tokens is not None:
            data = torch.cat([torch.tensor([prefixed_tokens]),data],dim=1)
        with torch.no_grad():
            model(data.to('cuda'))
        num_layers = len(model.model.layers)
        seq_np = np.zeros((14, num_layers))  # Changed from 5 to 14 rows (3 min + 1 median + 10 top values)
        for block_index in range(num_layers):
            if layer_name == 'hidden_state':
                entire_name = f'model.layers.{block_index}'
            elif layer_name == 'down_proj':
                entire_name = f'model.layers.{block_index}.mlp.down_proj'
            elif layer_name == 'up_proj':
                entire_name = f'model.layers.{block_index}.mlp.up_proj'
            elif layer_name == 'gate_proj':
                entire_name = f'model.layers.{block_index}.mlp.gate_proj'
            elif layer_name == 'q_proj':
                entire_name = f'model.layers.{block_index}.self_attn.q_proj'
            elif layer_name == 'k_proj':
                entire_name = f'model.layers.{block_index}.self_attn.k_proj'
            elif layer_name == 'v_proj':
                entire_name = f'model.layers.{block_index}.self_attn.v_proj'
            elif layer_name == 'o_proj':
                entire_name = f'model.layers.{block_index}.self_attn.o_proj'
            elif 'apply_rotary_pos_emb_qk_rotation_wrapper' in layer_name:
                entire_name = f'model.layers.{block_index}.self_attn.{layer_name}'
            else:
                raise NotImplementedError(f"Layer name '{layer_name}' not supported")
            activation_abs = activation_dict[entire_name].abs()
            activation_abs = activation_abs.max(dim=-1).values
            sort_res = torch.sort(activation_abs.flatten(), descending=False)
            seq_np[:3, block_index] = sort_res.values[:3].cpu() # min 1, min 2, min 3
            seq_np[3, block_index] = torch.median(activation_abs).cpu() # median

            # Get top 10 values (sorted in descending order)
            sort_res_desc = torch.sort(activation_abs.flatten(), descending=True)
            # Store top 1 through top 10 values
            top_k = min(10, len(sort_res_desc.values))  # Handle case where we have fewer than 10 values
            seq_np[4:4+top_k, block_index] = sort_res_desc.values[:top_k].cpu()
        stats.append(seq_np)
    return stats


def stat_layer_wise_outlier_token_number(dataloader, output_activation, model, outlier_threshold=50, outlier_object='hidden_state'):
    stats = []
    data_num = len(dataloader)
    for i in range(data_num):
        data = dataloader[i][0]
        # The model forward pass should populate output_activation through hooks
        # that were registered before this function was called
        with torch.no_grad():
            model(data.to('cuda'))
        
        # Debug: Check if activation dict is populated
        if not output_activation:
            raise ValueError(f"Activation dictionary is empty after forward pass. Expected keys like 'model.layers.0' for outlier_object='{outlier_object}'")
        
        num_layers = len(model.model.layers)
        seq_np = np.zeros((1, num_layers))
        for block_index in range(num_layers):
            if outlier_object == 'hidden_state':
                entire_name = f'model.layers.{block_index}'
                activation_abs = output_activation[entire_name].abs()
                activation_abs = activation_abs.max(dim=-1).values
                sort_res = torch.sort(activation_abs.flatten(), descending=True)
                # ratio = sort_res.values / sort_res.values.median()
                num = (sort_res.values > outlier_threshold).sum()
                seq_np[0, block_index] = num.cpu()
            elif outlier_object == 'down_proj':
                entire_name = f'model.layers.{block_index}.mlp.down_proj'
                activation_abs = output_activation[entire_name].abs()
                activation_abs = activation_abs.max(dim=-1).values
                sort_res = torch.sort(activation_abs.flatten(), descending=True)
                # ratio = sort_res.values / sort_res.values.median()
                num = (sort_res.values > outlier_threshold).sum()
                seq_np[0, block_index] = num.cpu()
            elif outlier_object == 'swish':
                entire_name = f'model.layers.{block_index}.mlp.gate_proj'
                activation_abs = output_activation[entire_name].abs()
                activation_abs = activation_abs.max(dim=-1).values
                sort_res = torch.sort(activation_abs.flatten(), descending=True)
                ratio = sort_res.values / sort_res.values.median()
                num = (sort_res.values > outlier_threshold).sum()
                seq_np[0, block_index] = num.cpu()
            elif outlier_object == 'q_k_up_gate':
                # Aggregate outliers from multiple projection layers
                layer_names = ['q_proj', 'k_proj', 'up_proj', 'gate_proj']
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',
                    f'model.layers.{block_index}.self_attn.k_proj',
                    f'model.layers.{block_index}.mlp.up_proj',
                    f'model.layers.{block_index}.mlp.gate_proj'
                ]

                all_outliers = 0
                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        ratio = sort_res.values / sort_res.values.median()
                        layer_outliers = (sort_res.values > outlier_threshold).sum()
                        all_outliers += layer_outliers

                seq_np[0, block_index] = all_outliers.cpu()
            elif outlier_object == 'all':
                layer_names = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'gate_proj', 'down_proj']
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',
                    f'model.layers.{block_index}.self_attn.k_proj',
                    f'model.layers.{block_index}.self_attn.v_proj',
                    f'model.layers.{block_index}.self_attn.o_proj',
                    f'model.layers.{block_index}.mlp.up_proj',
                    f'model.layers.{block_index}.mlp.gate_proj',
                    f'model.layers.{block_index}.mlp.down_proj'
                ]
                all_outliers = 0
                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        ratio = sort_res.values / sort_res.values.median()
                        layer_outliers = (sort_res.values > outlier_threshold).sum()
                        all_outliers += layer_outliers
                seq_np[0, block_index] = all_outliers.cpu()
            elif outlier_object == 'ckks':
                # CKKS-optimized: targets inputs to exp(), 1/sqrt(), and SiLU()
                # - q_proj, k_proj: outputs feed into Q@K^T (softmax input)
                # - gate_proj: output is SiLU input
                # - hidden_state: input to RMSNorm (for 1/sqrt())
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',  # softmax (Q)
                    f'model.layers.{block_index}.self_attn.k_proj',  # softmax (K)
                    f'model.layers.{block_index}.mlp.gate_proj',     # SiLU input
                ]
                all_outliers = 0
                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        layer_outliers = (sort_res.values > outlier_threshold).sum()
                        all_outliers += layer_outliers
                # Also check hidden_state for RMSNorm input
                hidden_name = f'model.layers.{block_index}'
                if hidden_name in output_activation:
                    activation_abs = output_activation[hidden_name].abs()
                    activation_abs = activation_abs.max(dim=-1).values
                    sort_res = torch.sort(activation_abs.flatten(), descending=True)
                    layer_outliers = (sort_res.values > outlier_threshold).sum()
                    all_outliers += layer_outliers
                seq_np[0, block_index] = all_outliers.cpu()
            else:
                raise NotImplementedError
        stats.append(seq_np)
    return stats

def stat_outlier_token_number(dataloader, output_activation, model, outlier_threshold=50, outlier_object='hidden_state'):
    stats = stat_layer_wise_outlier_token_number(dataloader, output_activation, model, outlier_threshold, outlier_object)
    stats = np.vstack(stats)
    stats = np.max(stats, axis=1) # sequence-wise outlier-token number
    return stats.astype(int)


def stat_outlier_token_position(dataloader, output_activation, model, prefixed_tokens=None, outlier_threshold=20, outlier_object='hidden_state'):
    stats = []
    data_num = len(dataloader)
    for i in range(data_num):
        data = dataloader[i][0]
        if prefixed_tokens is not None:
            data = torch.cat([torch.tensor([prefixed_tokens]),data],dim=1)
        with torch.no_grad():
            model(data.to('cuda'))
        num_layers = len(model.model.layers)
        for block_index in range(num_layers):
            if outlier_object == 'hidden_state':
                entire_name = f'model.layers.{block_index}'
            elif outlier_object == 'down_proj':
                entire_name = f'model.layers.{block_index}.mlp.down_proj'
            elif outlier_object == 'swish':
                entire_name = f'model.layers.{block_index}.mlp.gate_proj'
            elif outlier_object == 'ckks':
                # CKKS: check multiple layers for outliers
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',
                    f'model.layers.{block_index}.self_attn.k_proj',
                    f'model.layers.{block_index}.mlp.gate_proj',
                    f'model.layers.{block_index}',  # hidden_state for RMSNorm
                ]
                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        ratio = sort_res.values / sort_res.values.median()
                        num = (ratio > outlier_threshold).sum()
                        if num > 0:
                            stats += sort_res.indices[:num].tolist()
                continue  # Skip the common code below since we handled it
            else:
                raise NotImplementedError
            activation_abs = output_activation[entire_name].abs()
            activation_abs = activation_abs.max(dim=-1).values
            sort_res = torch.sort(activation_abs.flatten(), descending=True)
            ratio = sort_res.values / sort_res.values.median()
            num = (ratio > outlier_threshold).sum()
            if num > 0:
                stats += sort_res.indices[:num].tolist()
    return stats


def stat_outlier_token(dataloader, output_activation, model, tokenizer=None, decode=False, outlier_threshold=20, outlier_object='hidden_state'):
    stats = []
    data_num = len(dataloader)
    for i in range(data_num):
        data = dataloader[i][0]
        with torch.no_grad():
            model(data.to('cuda'))
        num_layers = len(model.model.layers)
        for block_index in range(num_layers):
            if outlier_object == 'hidden_state':
                entire_name = f'model.layers.{block_index}'
                activation_abs = output_activation[entire_name].abs()
                activation_abs = activation_abs.max(dim=-1).values
                sort_res = torch.sort(activation_abs.flatten(), descending=True)
                ratio = sort_res.values / sort_res.values.median()
                num = (ratio > outlier_threshold).sum()
                if num > 0:
                    selected_token_indexs = sort_res.indices[:num]
                    for token_index in selected_token_indexs:
                        if token_index == 0:
                            continue
                        else:
                            if decode:
                                content = tokenizer.decode(data[0][token_index])
                                if content =='\n':
                                    content = '\\n'
                                stats.append(f"'{content}'")
                            else:
                                stats.append(data[0][token_index].item())
            elif outlier_object == 'swish':
                entire_name = f'model.layers.{block_index}.mlp.gate_proj'
                activation_abs = output_activation[entire_name].abs()
                activation_abs = activation_abs.max(dim=-1).values
                sort_res = torch.sort(activation_abs.flatten(), descending=True)
                ratio = sort_res.values / sort_res.values.median()
                num = (sort_res.values > outlier_threshold).sum()
                if num > 0:
                    selected_token_indexs = sort_res.indices[:num]
                    for token_index in selected_token_indexs:
                        if token_index == 0:
                            continue
                        else:
                            if decode:
                                content = tokenizer.decode(data[0][token_index])
                                if content =='\n':
                                    content = '\\n'
                                stats.append(f"'{content}'")
                            else:
                                stats.append(data[0][token_index].item())
            elif outlier_object == 'down_proj':
                entire_name = f'model.layers.{block_index}.mlp.down_proj'
                activation_abs = output_activation[entire_name].abs()
                activation_abs = activation_abs.max(dim=-1).values
                sort_res = torch.sort(activation_abs.flatten(), descending=True)
                ratio = sort_res.values / sort_res.values.median()
                num = (ratio > outlier_threshold).sum()
                if num > 0:
                    selected_token_indexs = sort_res.indices[:num]
                    for token_index in selected_token_indexs:
                        if token_index == 0:
                            continue
                        else:
                            if decode:
                                content = tokenizer.decode(data[0][token_index])
                                if content =='\n':
                                    content = '\\n'
                                stats.append(f"'{content}'")
                            else:
                                stats.append(data[0][token_index].item())
            elif outlier_object == 'q_k_up_gate':
                # Collect outlier tokens from multiple projection layers
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',
                    f'model.layers.{block_index}.self_attn.k_proj',
                    f'model.layers.{block_index}.mlp.up_proj',
                    f'model.layers.{block_index}.mlp.gate_proj'
                ]

                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        ratio = sort_res.values / sort_res.values.median()
                        num = (ratio > outlier_threshold).sum()
                        if num > 0:
                            selected_token_indexs = sort_res.indices[:num]
                            for token_index in selected_token_indexs:
                                if token_index == 0:
                                    continue
                                else:
                                    if decode:
                                        content = tokenizer.decode(data[0][token_index])
                                        if content =='\n':
                                            content = '\\n'
                                        stats.append(f"'{content}'")
                                    else:
                                        stats.append(data[0][token_index].item())
            elif outlier_object == 'all':
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',
                    f'model.layers.{block_index}.self_attn.k_proj',
                    f'model.layers.{block_index}.self_attn.v_proj',
                    f'model.layers.{block_index}.self_attn.o_proj',
                    f'model.layers.{block_index}.mlp.up_proj',
                    f'model.layers.{block_index}.mlp.gate_proj',
                    f'model.layers.{block_index}.mlp.down_proj'
                ]
                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        ratio = sort_res.values / sort_res.values.median()
                        num = (ratio > outlier_threshold).sum()
                        if num > 0:
                            selected_token_indexs = sort_res.indices[:num]
                            for token_index in selected_token_indexs:
                                if token_index == 0:
                                    continue
                                else:
                                    if decode:
                                        content = tokenizer.decode(data[0][token_index])
                                        if content =='\n':
                                            content = '\\n'
                                        stats.append(f"'{content}'")
                                    else:
                                        stats.append(data[0][token_index].item())
            elif outlier_object == 'ckks':
                # CKKS-optimized: targets inputs to exp(), 1/sqrt(), and SiLU()
                layer_paths = [
                    f'model.layers.{block_index}.self_attn.q_proj',  # softmax (Q)
                    f'model.layers.{block_index}.self_attn.k_proj',  # softmax (K)
                    f'model.layers.{block_index}.mlp.gate_proj',     # SiLU input
                ]
                for layer_path in layer_paths:
                    if layer_path in output_activation:
                        activation_abs = output_activation[layer_path].abs()
                        activation_abs = activation_abs.max(dim=-1).values
                        sort_res = torch.sort(activation_abs.flatten(), descending=True)
                        num = (sort_res.values > outlier_threshold).sum()
                        if num > 0:
                            selected_token_indexs = sort_res.indices[:num]
                            for token_index in selected_token_indexs:
                                if token_index == 0:
                                    continue
                                else:
                                    if decode:
                                        content = tokenizer.decode(data[0][token_index])
                                        if content == '\n':
                                            content = '\\n'
                                        stats.append(f"'{content}'")
                                    else:
                                        stats.append(data[0][token_index].item())
                # Also check hidden_state for RMSNorm input
                hidden_name = f'model.layers.{block_index}'
                if hidden_name in output_activation:
                    activation_abs = output_activation[hidden_name].abs()
                    activation_abs = activation_abs.max(dim=-1).values
                    sort_res = torch.sort(activation_abs.flatten(), descending=True)
                    num = (sort_res.values > outlier_threshold).sum()
                    if num > 0:
                        selected_token_indexs = sort_res.indices[:num]
                        for token_index in selected_token_indexs:
                            if token_index == 0:
                                continue
                            else:
                                if decode:
                                    content = tokenizer.decode(data[0][token_index])
                                    if content == '\n':
                                        content = '\\n'
                                    stats.append(f"'{content}'")
                                else:
                                    stats.append(data[0][token_index].item())
            else:
                raise NotImplementedError
    return stats


def get_activation_hook_2(layer_name, activation_dict, is_input=True):
    def hook(model, input, output):
        if is_input:
            activation_dict[layer_name] = input[0]
        else:
            activation_dict[layer_name] = output[0]
    return hook

def get_nrom_and_decoder_class(model_family, model):
    if model_family == 'llama':

        # Try to get actual classes from the model instance (for CKKS compatibility)
        if hasattr(model, 'model') and hasattr(model.model, 'layers') and len(model.model.layers) > 0:
            decoder_class = model.model.layers[0].__class__
            norm_class = model.model.layers[0].input_layernorm.__class__
        else:
            # Fallback to standard transformers classes
            from transformers.models.llama.modeling_llama import LlamaRMSNorm,LlamaDecoderLayer
            norm_class = LlamaRMSNorm
            decoder_class = LlamaDecoderLayer
    elif model_family == 'qwen':
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm,Qwen2DecoderLayer
        norm_class = Qwen2RMSNorm
        decoder_class = Qwen2DecoderLayer
    elif model_family == 'mistral':
        from transformers.models.mistral.modeling_mistral import MistralRMSNorm,MistralDecoderLayer
        norm_class = MistralRMSNorm
        decoder_class = MistralDecoderLayer
    elif model_family == 'gemma':
        from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm,Gemma2DecoderLayer
        norm_class = Gemma2RMSNorm
        decoder_class = Gemma2DecoderLayer
    elif model_family == 'internlm':
        norm_class = model.model.layers[0].attention_norm.__class__
        decoder_class = model.model.layers[0].__class__
    elif model_family == 'phi':
        norm_class = model.model.layers[0].input_layernorm.__class__
        decoder_class = model.model.layers[0].__class__
    else:
        raise NotImplementedError
    return norm_class, decoder_class

def get_down_proj_name(model_family):
    if model_family in ['llama', 'qwen', 'mistral', 'phi']:
        name = 'down_proj'
    elif model_family == 'internlm':
        name = 'w2'
    else:
        raise NotImplementedError
    return name


def get_prefixed_tokens(dataloader, model, tokenizer, model_name, outlier_threshold=64, activation_type='down_proj'):
    activation_dict = {}
    model_family = model_name.split('-')[0].lower()
    norm_class, decoder_class = get_nrom_and_decoder_class(model_family, model)
    down_proj_name = get_down_proj_name(model_family)
    if activation_type == 'hidden_state':
        is_input = False
        target_class = decoder_class
    elif activation_type == 'down_proj':
        is_input = True
        from quantize.int_linear_fake import QuantLinear
        target_class = (torch.nn.Linear, QuantLinear)
    elif activation_type == 'swish':
        is_input = False
        from quantize.int_linear_fake import QuantLinear
        target_class = (torch.nn.Linear, QuantLinear)
        # Define the target layer names for swish activation
        target_layer_names = ['gate_proj']
    elif activation_type == 'q_k_up_gate':
        is_input = False
        from quantize.int_linear_fake import QuantLinear
        target_class = (torch.nn.Linear, QuantLinear)
        # Define the target layer names for multi-layer collection
        target_layer_names = ['q_proj', 'k_proj', 'up_proj', 'gate_proj']
    elif activation_type == 'all':
        is_input = False
        from quantize.int_linear_fake import QuantLinear
        target_class = (torch.nn.Linear, QuantLinear)
        target_layer_names = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'up_proj', 'gate_proj', 'down_proj']
    elif activation_type == 'ckks':
        # CKKS-optimized: targets inputs to exp(), 1/sqrt(), and SiLU()
        # - q_proj, k_proj: outputs feed into Q@K^T (softmax/exp input)
        # - gate_proj: output is SiLU input
        # - decoder layers: hidden_state is RMSNorm input (for 1/sqrt())
        is_input = False
        from quantize.int_linear_fake import QuantLinear
        target_class = (torch.nn.Linear, QuantLinear, decoder_class)
        target_layer_names = ['q_proj', 'k_proj', 'gate_proj']
    else:
        raise NotImplementedError

    hooks = []
    for name, layer in model.named_modules():
        if isinstance(layer, target_class):
            if activation_type == 'q_k_up_gate':
                # For q_k_up_gate, only register hooks for specified projection layers
                if any(proj_name in name for proj_name in target_layer_names):
                    hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
            elif activation_type == 'all':
                # For all activations, register hooks for all linear layers
                hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
            elif activation_type == 'down_proj':
                # For down_proj, only register hooks for down_proj layers
                if isinstance(layer, torch.nn.Linear) and not down_proj_name in name:
                    continue
                hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
            elif activation_type == 'swish':
                # For swish activation, only register hooks for gate_proj layers
                if any(layer_name in name for layer_name in target_layer_names):
                    hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
            elif activation_type == 'ckks':
                # For CKKS: register hooks for q_proj, k_proj, gate_proj (linear layers)
                # and decoder layers (for hidden_state/RMSNorm input)
                if isinstance(layer, decoder_class):
                    # Decoder layer output = hidden state (RMSNorm input)
                    hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
                elif any(proj_name in name for proj_name in target_layer_names):
                    # Linear projections for softmax and SiLU
                    hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
            else:
                # For other activation types (e.g., hidden_state)
                hooks.append(layer.register_forward_hook(get_activation_hook_2(name, activation_dict, is_input)))
    # Debug: Run model once to populate activation_dict before calling stat function
    if activation_dict == {} and hooks:
        # Run a forward pass to populate the activation_dict
        with torch.no_grad():
            sample_data = dataloader[0][0]
            model(sample_data.to('cuda'))
    
    stats = stat_layer_wise_outlier_token_number(dataloader, activation_dict, model, outlier_threshold, activation_type)
    outlier_num = int(np.ceil(np.mean(stats,axis=0).max()))
    # assert outlier_num > 0
    # find high-frequency outlier token
    stats = stat_outlier_token(dataloader, activation_dict, model, None,  False, outlier_threshold, activation_type)
    token_dict = Counter(stats)
    prefixed_tokens = []

    # corner case, filtering no necessary outlier token
    if len(token_dict)==1 and token_dict.most_common()[0][1]<0.1*len(dataloader):
        outlier_num -= 1
        token_dict = {}
    # for i in range(outlier_num-1):
    for i in range(outlier_num):
        if i > len(token_dict)-1:
            break
        prefixed_tokens.append(token_dict.most_common()[i][0])
    if 'qwen' in (model_name).lower():
        # start_token = tokenizer.encode('\n')     # qwen donot include bos token
        start_token = tokenizer.encode(tokenizer.eos_token, add_special_tokens=False)     # qwen has same [BOS] and [EOS]
        print('qwen model has same [BOS] and [EOS] token.')
    else:
        start_token = tokenizer.encode(tokenizer.bos_token, add_special_tokens=False)
    prefixed_tokens += start_token
    for h in hooks:
        h.remove()
    return prefixed_tokens


def get_input_modify_hook(modified_index, prefixed_tokens_num=0):
    def hook(model, input):
        input = input[0]
        # exclude pefixed tokens
        input_max = input[:, prefixed_tokens_num:].abs().max(dim=-1)
        input_max_sort =  torch.sort(input_max.values.flatten(), descending=True)
        outlier_threshold_value = input_max_sort.values[9]

        ratio = input_max_sort.values / outlier_threshold_value
        outlier_num = (ratio > 20).sum()


        sorted_indice = input_max_sort.indices[:outlier_num].sort().values
        if outlier_num - 1 >= modified_index:
            deal_index = sorted_indice[modified_index]
            # print(sorted_indice)
            deal_index += prefixed_tokens_num
            input[0][deal_index][input[0][deal_index].abs()>outlier_threshold_value] = 0
            # deal_index = sorted_indice[0]
            print(input_max_sort.values[:10])
            print(sorted_indice)


        return input
    return hook



def set_outlier_token_zero(model, model_name, modified_index=0, prefixed_tokens_num=0):
    model_family = model_name.split('-')[0].lower()
    down_proj_name = get_down_proj_name(model_family)
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Linear) and down_proj_name in name:
            layer.register_forward_pre_hook(get_input_modify_hook(modified_index,prefixed_tokens_num))


@torch.no_grad()
def stat_attention_qk_output(dataloader, model, prefixed_tokens, num_layers=None):
    """
    Capture Q@K^T (attention scores before softmax) using matmul monkey-patching.

    Returns array with shape (14, num_layers) containing:
    - Rows 0-2: min 1, min 2, min 3 values
    - Row 3: median value
    - Rows 4-13: top 1 through top 10 values
    """
    if num_layers is None:
        num_layers = len(model.model.layers)

    stats = []
    data_num = len(dataloader)

    for i in range(data_num):
        data = dataloader[i][0]
        if prefixed_tokens is not None:
            data = torch.cat([torch.tensor([prefixed_tokens]), data], dim=1)

        # Capture Q@K^T outputs via matmul monkey-patch
        captured_qk = []
        original_matmul = torch.matmul

        def capturing_matmul(a, b):
            result = original_matmul(a, b)
            # Detect Q@K^T: [batch, heads, seq, head_dim] @ [batch, heads, head_dim, seq] -> [batch, heads, seq, seq]
            if a.dim() == 4 and b.dim() == 4:
                if a.shape[-1] == b.shape[-2] and result.shape[-1] == result.shape[-2]:
                    # This is likely Q @ K^T (output is square: seq x seq)
                    if len(captured_qk) < num_layers:
                        captured_qk.append(result.detach().clone())
            return result

        torch.matmul = capturing_matmul
        try:
            model(data.to('cuda'))
        finally:
            torch.matmul = original_matmul

        # Process captured Q@K^T outputs
        seq_np = np.zeros((14, num_layers))
        for layer_idx, qk in enumerate(captured_qk[:num_layers]):
            # qk shape: [batch, heads, seq, seq]
            # Take max across last dim (key positions), then flatten
            activation_abs = qk.abs()
            activation_abs = activation_abs.max(dim=-1).values  # [batch, heads, seq]

            sort_res = torch.sort(activation_abs.flatten(), descending=False)
            seq_np[:3, layer_idx] = sort_res.values[:3].cpu()  # min 1, min 2, min 3
            seq_np[3, layer_idx] = torch.median(activation_abs).cpu()  # median

            sort_res_desc = torch.sort(activation_abs.flatten(), descending=True)
            top_k = min(10, len(sort_res_desc.values))
            seq_np[4:4+top_k, layer_idx] = sort_res_desc.values[:top_k].cpu()

        stats.append(seq_np)

    return stats


@torch.no_grad()
def stat_attention_score_v_output(dataloader, model, prefixed_tokens, num_layers=None):
    """
    Capture softmax(Q@K^T) @ V (attention output before o_proj) using matmul monkey-patching.

    Returns array with shape (14, num_layers) containing:
    - Rows 0-2: min 1, min 2, min 3 values
    - Row 3: median value
    - Rows 4-13: top 1 through top 10 values
    """
    if num_layers is None:
        num_layers = len(model.model.layers)

    stats = []
    data_num = len(dataloader)

    for i in range(data_num):
        data = dataloader[i][0]
        if prefixed_tokens is not None:
            data = torch.cat([torch.tensor([prefixed_tokens]), data], dim=1)

        # Capture score@V outputs via matmul monkey-patch
        captured_score_v = []
        matmul_count = [0]  # Track matmul calls per layer
        original_matmul = torch.matmul

        def capturing_matmul(a, b):
            result = original_matmul(a, b)
            # Detect score@V: [batch, heads, seq, seq] @ [batch, heads, seq, head_dim] -> [batch, heads, seq, head_dim]
            if a.dim() == 4 and b.dim() == 4:
                # score@V: first dim of a's last axis equals b's second-to-last (both seq)
                # and output is NOT square (seq x head_dim)
                if a.shape[-1] == b.shape[-2] and result.shape[-1] != result.shape[-2]:
                    # This is likely score @ V (output is not square)
                    if len(captured_score_v) < num_layers:
                        captured_score_v.append(result.detach().clone())
            return result

        torch.matmul = capturing_matmul
        try:
            model(data.to('cuda'))
        finally:
            torch.matmul = original_matmul

        # Process captured score@V outputs
        seq_np = np.zeros((14, num_layers))
        for layer_idx, sv in enumerate(captured_score_v[:num_layers]):
            # sv shape: [batch, heads, seq, head_dim]
            # Take max across last dim (head_dim), then flatten
            activation_abs = sv.abs()
            activation_abs = activation_abs.max(dim=-1).values  # [batch, heads, seq]

            sort_res = torch.sort(activation_abs.flatten(), descending=False)
            seq_np[:3, layer_idx] = sort_res.values[:3].cpu()  # min 1, min 2, min 3
            seq_np[3, layer_idx] = torch.median(activation_abs).cpu()  # median

            sort_res_desc = torch.sort(activation_abs.flatten(), descending=True)
            top_k = min(10, len(sort_res_desc.values))
            seq_np[4:4+top_k, layer_idx] = sort_res_desc.values[:top_k].cpu()

        stats.append(seq_np)

    return stats


@torch.no_grad()
def stat_invsqrt_n0_input(dataloader, model, prefixed_tokens, num_layers=None):
    """
    Capture InvSqrtN0 input: Σ exp(x/2) where x = Q@K^T attention scores.

    Based on CCS26 Softmax Algorithm:
    - InvSqrtN0 handles the first normalization iteration
    - Input = Σ exp(x_i/2) for all positions
    - Expected range: [1, 129]

    Returns:
        List of dicts per layer with: min, max, mean, median of Σ exp(x/2)
    """
    if num_layers is None:
        num_layers = model.config.num_hidden_layers

    stats = []

    for data_i, data in enumerate(dataloader):
        if data_i >= 1:  # Use first sample only
            break

        data = data[0]

        # Create attention mask for prefixed tokens
        if prefixed_tokens is not None and len(prefixed_tokens) > 0:
            prefix_tensor = torch.tensor([prefixed_tokens], device='cuda')
            full_input = torch.cat([prefix_tensor, data.to('cuda')], dim=1)
        else:
            full_input = data.to('cuda')

        # Capture Q@K^T via matmul monkey-patching
        captured_qk = []
        original_matmul = torch.matmul

        def capturing_matmul_n0(a, b):
            result = original_matmul(a, b)
            # Detect Q@K^T: output is square [batch, heads, seq, seq]
            if a.dim() == 4 and b.dim() == 4:
                if result.shape[-1] == result.shape[-2]:
                    if len(captured_qk) < num_layers:
                        captured_qk.append(result.detach().clone())
            return result

        torch.matmul = capturing_matmul_n0
        try:
            model(full_input)
        finally:
            torch.matmul = original_matmul

        # Process captured Q@K^T to compute Σ exp(x/2)
        # Get head_dim for proper scaling (Q@K^T needs to be divided by sqrt(head_dim))
        head_dim = model.config.hidden_size // model.config.num_attention_heads
        scale = 1.0 / (head_dim ** 0.5)

        layer_stats = []
        for layer_idx, qk in enumerate(captured_qk[:num_layers]):
            # qk shape: [batch, heads, seq, seq]
            # Scale Q@K^T by 1/sqrt(head_dim) to get actual attention scores
            qk_scaled = qk * scale

            # Apply causal mask (set future positions to -inf)
            seq_len = qk_scaled.shape[-1]
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=qk_scaled.device), diagonal=1).bool()
            qk_masked = qk_scaled.masked_fill(causal_mask, float('-inf'))

            # Compute exp(x/2) where x is the scaled attention score
            exp_half = torch.exp(qk_masked / 2.0)

            # Replace inf with 0 (masked positions)
            exp_half = torch.where(torch.isinf(exp_half) | torch.isnan(exp_half),
                                   torch.zeros_like(exp_half), exp_half)

            # Sum across key dimension (last dim) to get InvSqrtN0 input per query position
            sum_exp_half = exp_half.sum(dim=-1)  # [batch, heads, seq]

            # Collect statistics across all positions
            sum_flat = sum_exp_half.flatten()
            valid_sum = sum_flat[sum_flat > 0]  # Filter out zero sums

            if len(valid_sum) > 0:
                stats_dict = {
                    'min': valid_sum.min().item(),
                    'max': valid_sum.max().item(),
                    'mean': valid_sum.mean().item(),
                    'median': valid_sum.median().item(),
                }
            else:
                stats_dict = {'min': 0, 'max': 0, 'mean': 0, 'median': 0}

            layer_stats.append(stats_dict)

        stats.append(layer_stats)

    return stats


@torch.no_grad()
def stat_invsqrt_n1_input(dataloader, model, prefixed_tokens, num_layers=None):
    """
    Capture InvSqrtN1 input: Σ (softmax)² where softmax = softmax(Q@K^T).

    Based on CCS26 Softmax Algorithm:
    - InvSqrtN1 handles subsequent normalization iterations
    - Input = Σ (softmax_i)² for all positions
    - Expected range: [0.001, 1.22]

    Returns:
        List of dicts per layer with: min, max, mean, median of Σ (softmax)²
    """
    if num_layers is None:
        num_layers = model.config.num_hidden_layers

    stats = []

    for data_i, data in enumerate(dataloader):
        if data_i >= 1:  # Use first sample only
            break

        data = data[0]

        # Create attention mask for prefixed tokens
        if prefixed_tokens is not None and len(prefixed_tokens) > 0:
            prefix_tensor = torch.tensor([prefixed_tokens], device='cuda')
            full_input = torch.cat([prefix_tensor, data.to('cuda')], dim=1)
        else:
            full_input = data.to('cuda')

        # Capture Q@K^T via matmul monkey-patching
        captured_qk = []
        original_matmul = torch.matmul

        def capturing_matmul_n1(a, b):
            result = original_matmul(a, b)
            # Detect Q@K^T: output is square [batch, heads, seq, seq]
            if a.dim() == 4 and b.dim() == 4:
                if result.shape[-1] == result.shape[-2]:
                    if len(captured_qk) < num_layers:
                        captured_qk.append(result.detach().clone())
            return result

        torch.matmul = capturing_matmul_n1
        try:
            model(full_input)
        finally:
            torch.matmul = original_matmul

        # Process captured Q@K^T to compute Σ (softmax)²
        # Get head_dim for proper scaling (Q@K^T needs to be divided by sqrt(head_dim))
        head_dim = model.config.hidden_size // model.config.num_attention_heads
        scale = 1.0 / (head_dim ** 0.5)

        layer_stats = []
        for layer_idx, qk in enumerate(captured_qk[:num_layers]):
            # qk shape: [batch, heads, seq, seq]
            # Scale Q@K^T by 1/sqrt(head_dim) to get actual attention scores
            qk_scaled = qk * scale

            # Apply causal mask (set future positions to -inf)
            seq_len = qk_scaled.shape[-1]
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=qk_scaled.device), diagonal=1).bool()
            qk_masked = qk_scaled.masked_fill(causal_mask, float('-inf'))

            # Compute softmax along key dimension
            softmax_weights = torch.softmax(qk_masked, dim=-1)

            # Replace NaN with 0 (from softmax of all -inf rows)
            softmax_weights = torch.where(torch.isnan(softmax_weights),
                                          torch.zeros_like(softmax_weights), softmax_weights)

            # Compute sum of squared softmax weights per query position
            sum_softmax_sq = (softmax_weights ** 2).sum(dim=-1)  # [batch, heads, seq]

            # Collect statistics across all positions
            sum_flat = sum_softmax_sq.flatten()
            valid_sum = sum_flat[sum_flat > 0]  # Filter out zero sums

            if len(valid_sum) > 0:
                stats_dict = {
                    'min': valid_sum.min().item(),
                    'max': valid_sum.max().item(),
                    'mean': valid_sum.mean().item(),
                    'median': valid_sum.median().item(),
                }
            else:
                stats_dict = {'min': 0, 'max': 0, 'mean': 0, 'median': 0}

            layer_stats.append(stats_dict)

        stats.append(layer_stats)

    return stats
