#!/usr/bin/env python
# coding: utf-8


import os

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import datasets
from datasets import load_dataset, DatasetDict
import torch
import json
from peft import LoraConfig, TaskType, get_peft_model, PeftModel, get_peft_model_state_dict
from peft.tuners.lora import LoraLayer
import transformers
from transformers import (
    CONFIG_MAPPING,
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
    DataCollatorWithPadding,
    GenerationConfig
)
# import evaluate
from tqdm import tqdm
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import gc
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
import random
import argparse
import importlib
import types

import os
import torch

def setup_device(args):
    """
    根据 args.device 自动设置 CUDA_VISIBLE_DEVICES 环境变量。
    支持格式：
        --device 0
        --device 1
        --device cuda:1
        --device cpu
    """
    dev = str(args.device).lower()

    if dev in ["cpu", "none"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        args.device = torch.device("cpu")
        print("[Device] Using CPU.")
    else:
        # 提取 GPU ID
        if dev.startswith("cuda:"):
            gpu_id = dev.split(":")[1]
        else:
            gpu_id = dev  # e.g., "1"

        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
        args.device = torch.device("cuda:0")  # 逻辑 GPU 0 实际映射到物理 GPU {gpu_id}
        print(f"[Device] Using physical GPU {gpu_id} (logical cuda:0).")

    return args



# def partition_multi_task_dataset(task_name_list, tokenizer, alpha=0.5, train_samples_per_client=None, 
#                               test_samples_per_client=None, seed=42):
    
#     np.random.seed(seed)
#     random.seed(seed)
    
#     num_clients = len(task_name_list)
#     print(f"Creating datasets for {num_clients} clients with tasks: {task_name_list}")
    
#     unique_tasks = set(task_name_list)
#     task_datasets = {}
#     task_info = {}
    
#     task_available_indices = {}
    
#     for task_name in unique_tasks:
#         raw_datasets = load_dataset("glue", task_name)
        
#         num_labels = len(set(raw_datasets["train"]["label"]))

#         if task_name == "sst2":
#             sentence1_key, sentence2_key = "sentence", None
#         elif task_name == "qnli":
#             sentence1_key, sentence2_key = "question", "sentence"
#         elif task_name == "mnli":
#             sentence1_key, sentence2_key = "premise", "hypothesis"
#         elif task_name == "qqp":
#             sentence1_key, sentence2_key = "question1", "question2"
#         elif task_name == "rte" or task_name == "mrpc":
#             sentence1_key, sentence2_key = "sentence1", "sentence2"
#         else:
#             raise ValueError(f"Task {task_name} not supported")
        
#         validation_key = "validation_matched" if task_name == "mnli" else "validation"
        
#         task_datasets[task_name] = {
#             "raw_datasets": raw_datasets,
#             "num_labels": num_labels,
#             "sentence1_key": sentence1_key,
#             "sentence2_key": sentence2_key,
#             "validation_key": validation_key
#         }
        
#         train_labels = np.array([example['label'] for example in raw_datasets["train"]])
#         val_labels = np.array([example['label'] for example in raw_datasets[validation_key]])
        
#         task_available_indices[task_name] = {
#             "train": [np.where(train_labels == k)[0] for k in range(num_labels)],
#             validation_key: [np.where(val_labels == k)[0] for k in range(num_labels)]
#         }
        
#         if task_name == "mnli" and "validation_mismatched" in raw_datasets:
#             mismatched_labels = np.array([example['label'] for example in raw_datasets["validation_mismatched"]])
#             task_available_indices[task_name]["validation_mismatched"] = [
#                 np.where(mismatched_labels == k)[0] for k in range(num_labels)
#             ]
        
#         for split in task_available_indices[task_name]:
#             for k in range(num_labels):
#                 indices = task_available_indices[task_name][split][k].tolist()
#                 random.shuffle(indices)
#                 task_available_indices[task_name][split][k] = np.array(indices)
        
#         print(f"Dataset {task_name} has {num_labels} classes")
    
#     task_client_counts = {}
#     for task in unique_tasks:
#         task_client_counts[task] = sum(1 for t in task_name_list if t == task)
    
#     def partition_dataset_for_client(client_id, task_name, client_seed, task_client_idx):
#         client_random = random.Random(client_seed)
#         client_np_random = np.random.RandomState(client_seed)
        
#         task_data = task_datasets[task_name]
#         raw_datasets = task_data["raw_datasets"]
#         num_labels = task_data["num_labels"]
#         sentence1_key = task_data["sentence1_key"]
#         sentence2_key = task_data["sentence2_key"]
#         validation_key = task_data["validation_key"]

#         n_classes = num_labels

#         proportion = np.ones(n_classes) / n_classes
        
#         min_proportion = 0.01 

#         small_prop_indices = np.where(proportion < min_proportion)[0]
        
#         if len(small_prop_indices) > 0:
#             deficit = min_proportion * len(small_prop_indices) - proportion[small_prop_indices].sum()

#             large_prop_indices = np.where(proportion > min_proportion)[0]
            
#             if len(large_prop_indices) > 0:
#                 reduction_per_class = deficit / len(large_prop_indices)
#                 proportion[large_prop_indices] -= reduction_per_class
#                 proportion[small_prop_indices] = min_proportion

#                 proportion = proportion / proportion.sum()

#         print(f"Client {client_id} ({task_name}) class proportions: {proportion}")

#         train_size = train_samples_per_client
#         if train_size is None:
#             train_size = len(raw_datasets["train"]) // task_client_counts[task_name]
        
#         test_size = test_samples_per_client
#         if test_size is None:
#             test_size = len(raw_datasets[validation_key]) // task_client_counts[task_name]
        
#         print(f"Client {client_id} ({task_name}) train samples: {train_size}, test samples: {test_size}")

#         min_samples_per_class = 1

#         client_train_class_counts = np.round(proportion * train_size).astype(int)
#         client_val_class_counts = np.round(proportion * test_size).astype(int)

#         for k in range(n_classes):
#             if client_train_class_counts[k] < min_samples_per_class:
#                 client_train_class_counts[k] = min_samples_per_class
            
#             if client_val_class_counts[k] < min_samples_per_class:
#                 client_val_class_counts[k] = min_samples_per_class
        
#         train_diff = train_size - client_train_class_counts.sum()
#         if train_diff != 0:
#             available_train = [len(task_available_indices[task_name]["train"][k]) for k in range(n_classes)]
            
#             if train_diff > 0:
#                 classes_to_adjust = np.argsort(-np.array(available_train))
                
#                 for idx in classes_to_adjust:
#                     if train_diff > 0 and available_train[idx] > 0:
#                         add_count = min(train_diff, available_train[idx])
#                         client_train_class_counts[idx] += add_count
#                         train_diff -= add_count
                    
#                     if train_diff == 0:
#                         break
#             else:
#                 classes_to_adjust = np.argsort(-client_train_class_counts)
                
#                 for idx in classes_to_adjust:
                    
#                     if train_diff < 0 and client_train_class_counts[idx] > min_samples_per_class:
#                         remove_count = min(-train_diff, client_train_class_counts[idx] - min_samples_per_class)
#                         client_train_class_counts[idx] -= remove_count
#                         train_diff += remove_count
                    
#                     if train_diff == 0:
#                         break
        
#         val_diff = test_size - client_val_class_counts.sum()
#         if val_diff != 0:
#             available_val = [len(task_available_indices[task_name][validation_key][k]) for k in range(n_classes)]
            
#             if val_diff > 0:
#                 classes_to_adjust = np.argsort(-np.array(available_val))
                
#                 for idx in classes_to_adjust:
#                     if val_diff > 0 and available_val[idx] > 0:
#                         add_count = min(val_diff, available_val[idx])
#                         client_val_class_counts[idx] += add_count
#                         val_diff -= add_count
                    
#                     if val_diff == 0:
#                         break
#             else:
#                 classes_to_adjust = np.argsort(-client_val_class_counts)
                
#                 for idx in classes_to_adjust:
#                     if val_diff < 0 and client_val_class_counts[idx] > min_samples_per_class:
#                         remove_count = min(-val_diff, client_val_class_counts[idx] - min_samples_per_class)
#                         client_val_class_counts[idx] -= remove_count
#                         val_diff += remove_count
                    
#                     if val_diff == 0:
#                         break
        
#         client_train_indices = []
#         client_val_indices = []
        
#         for k in range(n_classes):
#             if client_train_class_counts[k] > 0:
#                 train_needed = client_train_class_counts[k]
#                 available_indices = task_available_indices[task_name]["train"][k]
                
#                 if train_needed <= len(available_indices):
#                     client_train_indices.extend(available_indices[:train_needed].tolist())
#                     task_available_indices[task_name]["train"][k] = available_indices[train_needed:]
#                 else:
#                     client_train_indices.extend(available_indices.tolist())
                    
#                     additional_needed = train_needed - len(available_indices)
#                     if additional_needed > 0:
#                         original_indices = np.where(np.array([example['label'] for example in raw_datasets["train"]]) == k)[0]
#                         used_indices = set(np.concatenate([client_train_indices] + 
#                                             [c_indices for c_idx, c_indices in enumerate(task_available_indices[task_name]["train"]) 
#                                             if c_idx != k]))
#                         available_pool = [idx for idx in original_indices if idx not in used_indices]
                        
#                         if available_pool:
#                             additional = client_np_random.choice(
#                                 available_pool, 
#                                 min(additional_needed, len(available_pool)), 
#                                 replace=False
#                             ).tolist()
#                         else:
#                             additional = client_np_random.choice(
#                                 original_indices, 
#                                 additional_needed, 
#                                 replace=True
#                             ).tolist()
                        
#                         client_train_indices.extend(additional)
                    
#                     task_available_indices[task_name]["train"][k] = np.array([])
            
#             if client_val_class_counts[k] > 0:
#                 val_needed = client_val_class_counts[k]
#                 available_indices = task_available_indices[task_name][validation_key][k]
                
#                 if val_needed <= len(available_indices):
#                     client_val_indices.extend(available_indices[:val_needed].tolist())
#                     task_available_indices[task_name][validation_key][k] = available_indices[val_needed:]
#                 else:
#                     client_val_indices.extend(available_indices.tolist())
                    
#                     additional_needed = val_needed - len(available_indices)
#                     if additional_needed > 0:
#                         original_indices = np.where(np.array([example['label'] for example in raw_datasets[validation_key]]) == k)[0]
#                         used_indices = set(np.concatenate([client_val_indices] + 
#                                             [c_indices for c_idx, c_indices in enumerate(task_available_indices[task_name][validation_key]) 
#                                             if c_idx != k]))
#                         available_pool = [idx for idx in original_indices if idx not in used_indices]
                        
#                         if available_pool:
#                             additional = client_np_random.choice(
#                                 available_pool, 
#                                 min(additional_needed, len(available_pool)), 
#                                 replace=False
#                             ).tolist()
#                         else:
#                             additional = client_np_random.choice(
#                                 original_indices, 
#                                 additional_needed, 
#                                 replace=True
#                             ).tolist()
                        
#                         client_val_indices.extend(additional)
                    
#                     task_available_indices[task_name][validation_key][k] = np.array([])
        
#         max_length = 128
#         def preprocess_function(examples):
#             texts = (
#                 (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
#             )
#             result = tokenizer(*texts, padding=False, max_length=max_length, truncation=True)
            
#             if "label" in examples:
#                 result["labels"] = examples["label"]
#             return result
        
#         client_train_data = raw_datasets["train"].select(client_train_indices)
#         client_val_data = raw_datasets[validation_key].select(client_val_indices)
        
#         client_train_tokenized = client_train_data.map(
#             preprocess_function,
#             batched=True,
#             remove_columns=raw_datasets["train"].column_names,
#             desc=f"Tokenizing train data for client {client_id}",
#         )
        
#         client_val_tokenized = client_val_data.map(
#             preprocess_function,
#             batched=True,
#             remove_columns=raw_datasets[validation_key].column_names,
#             desc=f"Tokenizing validation data for client {client_id}",
#         )
        
#         client_dict = {
#             "train": client_train_tokenized,
#             "validation": client_val_tokenized
#         }
        
#         if task_name == "mnli" and "validation_mismatched" in raw_datasets:
#             mismatched_val_indices = []
            
#             mismatched_size = test_size
#             client_mismatched_class_counts = np.round(proportion * mismatched_size).astype(int)
            
#             for k in range(n_classes):
#                 if client_mismatched_class_counts[k] < min_samples_per_class:
#                     client_mismatched_class_counts[k] = min_samples_per_class
            
#             diff = mismatched_size - client_mismatched_class_counts.sum()
#             if diff != 0:
#                 if diff > 0:
#                     classes_to_adjust = np.argsort(-proportion)
#                     for idx in classes_to_adjust:
#                         if diff > 0:
#                             client_mismatched_class_counts[idx] += 1
#                             diff -= 1
                        
#                         if diff == 0:
#                             break
#                 else:
#                     classes_to_adjust = np.argsort(-client_mismatched_class_counts)
#                     for idx in classes_to_adjust:
#                         if diff < 0 and client_mismatched_class_counts[idx] > min_samples_per_class:
#                             remove_count = min(-diff, client_mismatched_class_counts[idx] - min_samples_per_class)
#                             client_mismatched_class_counts[idx] -= remove_count
#                             diff += remove_count
                        
#                         if diff == 0:
#                             break
            
#             for k in range(n_classes):
#                 if client_mismatched_class_counts[k] > 0:
#                     mismatched_needed = client_mismatched_class_counts[k]
#                     available_indices = task_available_indices[task_name]["validation_mismatched"][k]
                    
#                     if mismatched_needed <= len(available_indices):
#                         mismatched_val_indices.extend(available_indices[:mismatched_needed].tolist())
#                         task_available_indices[task_name]["validation_mismatched"][k] = available_indices[mismatched_needed:]
#                     else:
#                         mismatched_val_indices.extend(available_indices.tolist())
                        
#                         additional_needed = mismatched_needed - len(available_indices)
#                         if additional_needed > 0:
#                             original_indices = np.where(np.array([example['label'] for example in raw_datasets["validation_mismatched"]]) == k)[0]
#                             used_indices = set(np.concatenate([mismatched_val_indices] + 
#                                                 [c_indices for c_idx, c_indices in enumerate(task_available_indices[task_name]["validation_mismatched"]) 
#                                                 if c_idx != k]))
#                             available_pool = [idx for idx in original_indices if idx not in used_indices]
                            
#                             if available_pool:
#                                 additional = client_np_random.choice(
#                                     available_pool, 
#                                     min(additional_needed, len(available_pool)), 
#                                     replace=False
#                                 ).tolist()
#                             else:
#                                 additional = client_np_random.choice(
#                                     original_indices, 
#                                     additional_needed, 
#                                     replace=True
#                                 ).tolist()
                            
#                             mismatched_val_indices.extend(additional)
                        
#                         task_available_indices[task_name]["validation_mismatched"][k] = np.array([])
            
#             client_mismatched_data = raw_datasets["validation_mismatched"].select(mismatched_val_indices)
#             client_mismatched_tokenized = client_mismatched_data.map(
#                 preprocess_function,
#                 batched=True,
#                 remove_columns=raw_datasets["validation_mismatched"].column_names,
#                 desc=f"Tokenizing mismatched validation for client {client_id}",
#             )
#             client_dict["validation_mismatched"] = client_mismatched_tokenized
        
#         return DatasetDict(client_dict)
    
#     client_datasets = {}
    
#     task_client_indices = {task: 0 for task in unique_tasks}
    
#     for client_id in range(num_clients):
#         task_name = task_name_list[client_id]
        
#         client_seed = seed * 10000 + client_id
        
#         task_client_idx = task_client_indices[task_name]
#         task_client_indices[task_name] += 1
        
#         client_datasets[client_id] = partition_dataset_for_client(
#             client_id, task_name, client_seed, task_client_idx
#         )
        
#         task_info[client_id] = {
#             "task_name": task_name,
#             "num_labels": task_datasets[task_name]["num_labels"]
#         }
        
#         print(f"\nClient {client_id} ({task_name}) dataset sizes:")
#         print(f"  Training: {len(client_datasets[client_id]['train'])}")
#         print(f"  Validation: {len(client_datasets[client_id]['validation'])}")
#         if task_name == "mnli" and "validation_mismatched" in client_datasets[client_id]:
#             print(f"  Validation Mismatched: {len(client_datasets[client_id]['validation_mismatched'])}")
        
#         for split in client_datasets[client_id]:
#             labels = [example["labels"] for example in client_datasets[client_id][split]]
#             unique, counts = np.unique(labels, return_counts=True)
#             class_counts = dict(zip(unique, counts))
#             print(f"  Class distribution in {split}: {class_counts}")
    
#     return client_datasets, task_info

def partition_multi_task_dataset(task_name_list, tokenizer, alpha=0.5, beta=0.5,
                                 train_samples_per_client=None,
                                 test_samples_per_client=None, seed=42):
    """
    - 当 task_name_list 中某个 task 出现多次：对该 task 的样本做 Dirichlet(α=alpha) 非IID划分（按类别）。
    - 当某个 task 仅出现一次：直接把该 task 的样本全部分配给对应客户端。
    - 若传入 train_samples_per_client / test_samples_per_client，将在该客户端被分到的样本池内再下采样到指定数量（不足则全取）。
    """

    import numpy as np
    import random
    from datasets import load_dataset, DatasetDict

    np.random.seed(seed)
    random.seed(seed)

    num_clients = len(task_name_list)
    print(f"Creating datasets for {num_clients} clients with tasks: {task_name_list}")

    unique_tasks = list(set(task_name_list))
    task_datasets = {}
    task_info = {}

    # ---- 读取每个任务的数据与关键信息 ----
    for task_name in unique_tasks:
        raw_datasets = load_dataset("glue", task_name)

        # 句子键
        if task_name == "sst2":
            sentence1_key, sentence2_key = "sentence", None
        elif task_name == "qnli":
            sentence1_key, sentence2_key = "question", "sentence"
        elif task_name == "mnli":
            sentence1_key, sentence2_key = "premise", "hypothesis"
        elif task_name == "qqp":
            sentence1_key, sentence2_key = "question1", "question2"
        elif task_name in ("rte", "mrpc"):
            sentence1_key, sentence2_key = "sentence1", "sentence2"
        else:
            raise ValueError(f"Task {task_name} not supported")

        # 验证集键
        validation_key = "validation_matched" if task_name == "mnli" else "validation"

        # 类别数
        train_labels = np.array([ex["label"] for ex in raw_datasets["train"]])
        num_labels = len(set(train_labels))

        task_datasets[task_name] = {
            "raw": raw_datasets,
            "num_labels": num_labels,
            "sentence1_key": sentence1_key,
            "sentence2_key": sentence2_key,
            "validation_key": validation_key
        }
        print(f"Dataset {task_name} has {num_labels} classes")

    # ---- 按任务聚合客户端索引 ----
    task_to_clients = {}
    for cid, t in enumerate(task_name_list):
        task_to_clients.setdefault(t, []).append(cid)

    # ---- 工具：按类别使用 Dirichlet 做 indices 划分 ----
    def dirichlet_partition_by_class(indices_by_class, n_clients, beta, rng):
        """
        indices_by_class: List[np.ndarray]，每个类别的样本索引（已打乱）
        返回：List[List[int]]，长度为 n_clients，每个元素是该客户端拿到的索引列表（全类别拼接）。
        """
        client_indices = [[] for _ in range(n_clients)]
        for cls_idxs in indices_by_class:
            if len(cls_idxs) == 0:
                continue
            # 每个类的样本先打乱
            rng.shuffle(cls_idxs)
            # 为该类在客户端间采样 Dirichlet 比例
            props = rng.dirichlet([beta] * n_clients)
            # 按比例切分
            cuts = (np.cumsum(props) * len(cls_idxs)).astype(int)
            prev = 0
            for i, cut in enumerate(cuts):
                take = cls_idxs[prev:cut]
                if len(take) > 0:
                    client_indices[i].extend(take.tolist())
                prev = cut
        # 最终每个客户端再打乱一次
        for i in range(n_clients):
            rng.shuffle(client_indices[i])
        return client_indices
    
    # 验证集均匀划分（IID）
    def uniform_partition_by_class(indices_by_class, n_clients, rng):
        client_indices = [[] for _ in range(n_clients)]
        for cls_idxs in indices_by_class:
            if len(cls_idxs) == 0:
                continue
            rng.shuffle(cls_idxs)
            # 平均切分
            cuts = np.linspace(0, len(cls_idxs), n_clients + 1, dtype=int)
            for i in range(n_clients):
                take = cls_idxs[cuts[i]:cuts[i+1]]
                if len(take) > 0:
                    client_indices[i].extend(take.tolist())
        for i in range(n_clients):
            rng.shuffle(client_indices[i])
        return client_indices

    # ---- 工具：等量下采样到目标数量（不足则全取） ----
    def maybe_downsample(pool_indices, target_size, rng):
        if target_size is None:
            return pool_indices
        if len(pool_indices) <= target_size:
            return pool_indices
        sel = rng.choice(pool_indices, size=target_size, replace=False)
        return sel.tolist()

    # ---- 预处理函数 ----
    max_length = 128
    def make_preprocess_fn(sentence1_key, sentence2_key):
        def preprocess_function(examples):
            texts = (examples[sentence1_key],) if sentence2_key is None else (examples[sentence1_key], examples[sentence2_key])
            result = tokenizer(*texts, padding=False, max_length=max_length, truncation=True)
            if "label" in examples:
                result["labels"] = examples["label"]
            return result
        return preprocess_function

    # ---- 为每个任务执行划分，并生成每个客户端的 DatasetDict ----
    client_datasets = {}
    for task_name, client_ids in task_to_clients.items():
        td = task_datasets[task_name]
        raw = td["raw"]
        nlabels = td["num_labels"]
        s1, s2 = td["sentence1_key"], td["sentence2_key"]
        val_key = td["validation_key"]

        rng = np.random.RandomState(seed * 1007 + hash(task_name) % (10**6))

        # --- 组装 per-class indices ---
        def per_class_indices(split_name):
            labels = np.array([ex["label"] for ex in raw[split_name]])
            idxs_by_class = []
            for k in range(nlabels):
                idxs = np.where(labels == k)[0]
                idxs = idxs.copy()
                rng.shuffle(idxs)
                idxs_by_class.append(idxs)
            return idxs_by_class

        train_by_class = per_class_indices("train")
        val_by_class = per_class_indices(val_key)
        has_mismatch = (task_name == "mnli" and "validation_mismatched" in raw)
        if has_mismatch:
            mm_by_class = per_class_indices("validation_mismatched")

        # --- 对 train/validation(/validation_mismatched) 做 Dirichlet 或直接全给 ---
        n_task_clients = len(client_ids)
        if n_task_clients == 1:
            # 只有一个客户端：全量给它
            train_parts = [np.concatenate(train_by_class).tolist()]
            val_parts = [np.concatenate(val_by_class).tolist()]
            if has_mismatch:
                mm_parts = [np.concatenate(mm_by_class).tolist()]
        else:
            train_parts = dirichlet_partition_by_class(train_by_class, n_task_clients, beta, rng)
            val_parts = uniform_partition_by_class(val_by_class, n_task_clients, rng)
            if has_mismatch:
                mm_parts = dirichlet_partition_by_class(mm_by_class, n_task_clients, beta, rng)

        # --- 逐客户端构建 DatasetDict ---
        preprocess_fn = make_preprocess_fn(s1, s2)

        # 若设置了 per-client 固定样本数，则进行下采样
        for local_pos, cid in enumerate(client_ids):
            # 下采样目标
            train_pool = train_parts[local_pos]
            val_pool   = val_parts[local_pos]
            # 目标数量：不传则不下采样；传了则“各客户端同量”
            train_take = maybe_downsample(train_pool, train_samples_per_client, rng)
            val_take   = maybe_downsample(val_pool,   test_samples_per_client,  rng)

            client_train = raw["train"].select(train_take)
            client_val   = raw[val_key].select(val_take)

            tok_train = client_train.map(
                preprocess_fn, batched=True,
                remove_columns=raw["train"].column_names,
                desc=f"Tokenizing train for client {cid} ({task_name})"
            )
            tok_val = client_val.map(
                preprocess_fn, batched=True,
                remove_columns=raw[val_key].column_names,
                desc=f"Tokenizing validation for client {cid} ({task_name})"
            )

            client_dict = {"train": tok_train, "validation": tok_val}

            if has_mismatch:
                mm_pool = mm_parts[local_pos]
                mm_take = maybe_downsample(mm_pool, test_samples_per_client, rng)
                client_mm = raw["validation_mismatched"].select(mm_take)
                tok_mm = client_mm.map(
                    preprocess_fn, batched=True,
                    remove_columns=raw["validation_mismatched"].column_names,
                    desc=f"Tokenizing mismatched for client {cid} ({task_name})"
                )
                client_dict["validation_mismatched"] = tok_mm

            client_datasets[cid] = DatasetDict(client_dict)

            # 记录 task_info
            task_info[cid] = {"task_name": task_name, "num_labels": nlabels}

            # 打印统计
            print(f"\nClient {cid} ({task_name}) dataset sizes:")
            print(f"  Training: {len(client_datasets[cid]['train'])}")
            print(f"  Validation: {len(client_datasets[cid]['validation'])}")
            if has_mismatch and "validation_mismatched" in client_datasets[cid]:
                print(f"  Validation Mismatched: {len(client_datasets[cid]['validation_mismatched'])}")

            for split in client_datasets[cid]:
                labels = [ex["labels"] for ex in client_datasets[cid][split]]
                uniq, cnt = np.unique(labels, return_counts=True)
                print(f"  Class distribution in {split}: {dict(zip(uniq, cnt))}")

    # ---- 返回时保证 client_id 全覆盖（以防有的任务只有一个客户端时已覆盖，这里补全没有被分配的情况）----
    # （正常不会发生，因为每个 cid 都在 task_to_clients 里）
    for cid in range(num_clients):
        if cid not in client_datasets:
            raise RuntimeError(f"Client {cid} did not receive any dataset. Check task_to_clients logic.")

    return client_datasets, task_info



class Client:
    def __init__(self, client_id, task_name, tokenizer, model_name, num_clients, rank=8, lora_n=4, adaptive=False, cache_path="./output", idx=None, output_file=None):
        self.client_id = client_id
        self.task_name = task_name
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.num_clients = num_clients
        self.rank = rank
        self.lora_n = lora_n
        self.adaptive = adaptive
        self.cache_path = cache_path
        self.local_model = None
        self.current_params = None
        self.datasets = None
        self.num_labels = None
        self.idx = idx
        self.output_file=output_file
        self.warmup_rounds = 5
        
    def set_dataset(self, dataset, num_labels):
        self.datasets = dataset
        self.num_labels = num_labels
    
    def load_model(self):
        if self.local_model is None:
            self.local_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                cache_dir=self.cache_path,
                num_labels=self.num_labels,
            )
            
            peft_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                target_modules=["query", "value"],
                inference_mode=False,
                r=self.rank,
                lora_alpha=16,
                lora_dropout=0.05,
                lora_nums=self.lora_n,
                adaptive=self.adaptive,
                idx=self.idx,
                k=self.lora_n,
                bias="none"
            )
            
            self.local_model = get_peft_model(self.local_model, peft_config)
            
            if self.current_params is not None:
                self.load_params(self.current_params)
    
    def unload_model(self):
        if self.local_model is not None:
            self.current_params = self.get_lora_params()['params']
            del self.local_model
            self.local_model = None
            torch.cuda.empty_cache()
            gc.collect()
        
    def get_lora_params(self):
        lora_params = {
            'client_id': self.client_id,
            'params': {}
        }
        for name, param in self.local_model.named_parameters():
            if 'lora_A' in name or 'lora_B' in name or 'lora_route' in name or 'classifier' in name:
                lora_params['params'][name] = param.data.clone()
        return lora_params
    
    def get_lora_params_and_save_by_module(self, round_id, personal_dir):
        lora_params = {
            'client_id': self.client_id,
            'params': {}
        }

        target_modules = ["query", "value"]
        lora_A_dict = {module: [] for module in target_modules}
        lora_B_dict = {module: [] for module in target_modules}

        for name, param in self.local_model.named_parameters():
            if 'lora_A' in name or 'lora_B' in name or 'lora_route' in name or 'classifier' in name:
                lora_params['params'][name] = param.data.clone()

            for module in target_modules:
                if module in name:
                    if 'lora_A0' in name:
                        lora_A_dict[module].append(param.data.clone().cpu().numpy())
                    elif 'lora_B0' in name:
                        lora_B_dict[module].append(param.data.clone().cpu().numpy())

        param_dir = os.path.join(personal_dir, "lora_params")
        os.makedirs(param_dir, exist_ok=True)

        for module in target_modules:
            if lora_A_dict[module]:  
                np.save(os.path.join(param_dir, f'{module}_lora_A_client_{self.client_id}_{round_id}.npy'), np.array(lora_A_dict[module]))
            if lora_B_dict[module]:  
                np.save(os.path.join(param_dir, f'{module}_lora_B_client_{self.client_id}_{round_id}.npy'), np.array(lora_B_dict[module]))

        return lora_params
    
    def load_params(self, params_or_path):
        if isinstance(params_or_path, dict):
            params_to_load = params_or_path['params'] if 'params' in params_or_path else params_or_path
            self.local_model.load_state_dict(params_to_load, strict=False)
        else:
            self.local_model.load_adapter(params_or_path, adapter_name="default")
            

    def local_training(self, lr=2e-4, epochs=1, batch_size=32, gradient_accumulation_steps=1, lora_client_map=None, freezeA=False, freezeB=False):
        self.local_model.train()

        if lora_client_map is None:
            raise ValueError("lora_client_map is required for local_training after warmup")

        client_lora_group = None
        for lora_idx, client_indices in lora_client_map.items():
            if self.client_id in client_indices:
                client_lora_group = int(lora_idx)
                break

        if client_lora_group is None:
            print(f"Client {self.client_id} is a dummy client or not found in lora_client_map")
            print(f"Training all LoRA modules for client {self.client_id}")

            for name, param in self.local_model.named_parameters():
                if 'lora_A' in name or 'lora_B' in name or 'lora_route' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            print(f"Client {self.client_id} belongs to LoRA group {client_lora_group}")
            for name, param in self.local_model.named_parameters():
                lora_a_pattern = f'lora_A{client_lora_group}'
                lora_b_pattern = f'lora_B{client_lora_group}'

                if lora_a_pattern in name or lora_b_pattern in name or 'lora_route' in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        # freeze A or B matrices if specified
        if freezeA:
            for name, param in self.local_model.named_parameters():
                if 'lora_A' in name:
                    param.requires_grad = False
        if freezeB:
            for name, param in self.local_model.named_parameters():
                if 'lora_B' in name:
                    param.requires_grad = False

        trainable_params = [p for p in self.local_model.parameters() if p.requires_grad]
        print(f"Number of trainable parameters: {len(trainable_params)}")
        if len(trainable_params) == 0:
            raise ValueError("No trainable parameters found!")

        training_args = TrainingArguments(
            output_dir=f"{self.cache_path}/{self.rank}_{self.lora_n}_proposed/client_{self.client_id}_checkpoints",
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=epochs,
            learning_rate=lr,
            fp16=True,
            logging_steps=5,
            optim="adamw_torch",
            weight_decay=0.05,
            evaluation_strategy="no",
            save_strategy="no",
            save_total_limit=1,
            remove_unused_columns=False,
            gradient_checkpointing=False
        )

        trainer = Trainer(
            model=self.local_model,
            args=training_args,
            train_dataset=self.datasets["train"],
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPadding(self.tokenizer)
        )

        # trainer.train()
        train_output = trainer.train()
        metrics = train_output.metrics

        print(f"Training metrics for client {self.client_id}:")
        print(metrics)

        # -----------------------------
        # 保存日志（按 client_id / task 分组）
        # -----------------------------
        if self.output_file:
            os.makedirs(os.path.dirname(self.output_file), exist_ok=True)

            # 读取现有日志
            if os.path.exists(self.output_file):
                try:
                    with open(self.output_file, "r") as f:
                        all_logs = json.load(f)
                except json.JSONDecodeError:
                    all_logs = {}
            else:
                all_logs = {}

            client_key = f"client_{self.client_id}"
            task_key = self.task_name

            # 初始化嵌套结构
            if client_key not in all_logs:
                all_logs[client_key] = {}
            if task_key not in all_logs[client_key]:
                all_logs[client_key][task_key] = []

            # 追加当前训练结果
            record = metrics.copy()
            record["epoch"] = float(metrics.get("epoch", 0))
            record["round"] = self.warmup_rounds + len(all_logs[client_key][task_key])  # 自动编号

            all_logs[client_key][task_key].append(record)

            # 写回文件
            with open(self.output_file, "w") as f:
                json.dump(all_logs, f, indent=2)

            print(f"✅ Training log appended for {client_key}/{task_key} at {self.output_file}")


        return metrics
        
    def evaluate_model(self, output_file=None):
        self.local_model.eval()
        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            return {"accuracy": (predictions == labels).astype(np.float32).mean().item()}

        eval_args = TrainingArguments(
            output_dir=f"{self.cache_path}/temp_eval_output",
            per_device_eval_batch_size=256,
            fp16=True,  
            report_to="none" 
        )

        metrics = Trainer(
            model=self.local_model,
            args=eval_args,
            eval_dataset=self.datasets["validation"],
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPadding(self.tokenizer),
            compute_metrics=compute_metrics 
        ).evaluate()

        print(f"Evaluation metrics for client {self.client_id} on validation dataset:")
        print(metrics)

        if output_file:
            with open(output_file, 'w') as f:
                json.dump({
                    'client_id': self.client_id,
                    'task': self.task_name,
                    'dataset_type': 'validation',
                    'metrics': metrics
                }, f, indent=2)
            print(f'The output file is stored at {output_file}')

        return metrics


class WarmupClient(Client):
    def __init__(self, client_id, task_name, tokenizer, model_name, num_clients, rank=8, cache_path="./output", output_file=None):
        
        super().__init__(client_id, task_name, tokenizer, model_name, num_clients, rank, lora_n=1, adaptive=False, cache_path=cache_path, output_file=None)
        
    def load_model(self):
        
        if self.local_model is None:
            self.local_model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                cache_dir=self.cache_path,
                num_labels=self.num_labels,
            )
            
            peft_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                target_modules=["query", "value"],
                inference_mode=False,
                r=self.rank,
                lora_alpha=16,
                lora_dropout=0.05,
                lora_nums=1,
                adaptive=False, 
                idx=0,  
                k=1, 
                bias="none"
            )
            
            self.local_model = get_peft_model(self.local_model, peft_config)
            
            if self.current_params is not None:
                self.load_params(self.current_params)

    def local_training(self, lr=2e-4, epochs=1, batch_size=32, gradient_accumulation_steps=1, freezeA=False, freezeB=False):
        self.local_model.train()

        for name, param in self.local_model.named_parameters():
            if 'lora_A' in name or 'lora_B' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        
        # freeze A or B matrices if specified
        if freezeA:
            for name, param in self.local_model.named_parameters():
                if 'lora_A' in name:
                    param.requires_grad = False
        if freezeB:
            for name, param in self.local_model.named_parameters():
                if 'lora_B' in name:
                    param.requires_grad = False

        trainable_params = [p for p in self.local_model.parameters() if p.requires_grad]
        print(f"Number of trainable parameters: {len(trainable_params)}")
        if len(trainable_params) == 0:
            raise ValueError("No trainable parameters found!")

        training_args = TrainingArguments(
            output_dir=f"{self.cache_path}/warmup/client_{self.client_id}_checkpoints",
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=epochs,
            learning_rate=lr,
            fp16=True,
            logging_steps=5,
            optim="adamw_torch",
            weight_decay=0.05,
            evaluation_strategy="no",
            save_strategy="no",
            save_total_limit=1,
            remove_unused_columns=False,
            gradient_checkpointing=False
        )

        trainer = Trainer(
            model=self.local_model,
            args=training_args,
            train_dataset=self.datasets["train"],
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPadding(self.tokenizer)
        )

        # trainer.train()
        train_output = trainer.train()
        metrics = train_output.metrics

        print(f"Training metrics for client {self.client_id}:")
        print(metrics)

        # -----------------------------
        # 保存日志（按 client_id / task 分组）
        # -----------------------------
        if self.output_file:
            os.makedirs(os.path.dirname(self.output_file), exist_ok=True)

            # 读取现有日志
            if os.path.exists(self.output_file):
                try:
                    with open(self.output_file, "r") as f:
                        all_logs = json.load(f)
                except json.JSONDecodeError:
                    all_logs = {}
            else:
                all_logs = {}

            client_key = f"client_{self.client_id}"
            task_key = self.task_name

            # 初始化嵌套结构
            if client_key not in all_logs:
                all_logs[client_key] = {}
            if task_key not in all_logs[client_key]:
                all_logs[client_key][task_key] = []

            # 追加当前训练结果
            record = metrics.copy()
            record["epoch"] = float(metrics.get("epoch", 0))
            record["round"] = len(all_logs[client_key][task_key])  # 自动编号

            all_logs[client_key][task_key].append(record)

            # 写回文件
            with open(self.output_file, "w") as f:
                json.dump(all_logs, f, indent=2)

            print(f"✅ Training log appended for {client_key}/{task_key} at {self.output_file}")


        return metrics

    def get_lora_params(self):
        lora_params = {
            'client_id': self.client_id,
            'params': {}
        }
        for name, param in self.local_model.named_parameters():
            if 'lora_A' in name or 'lora_B' in name or 'classifier' in name:
                lora_params['params'][name] = param.data.clone()
        return lora_params
    
    def get_lora_params_and_save_by_module(self, round_id, personal_dir):
        lora_params = {
            'client_id': self.client_id,
            'params': {}
        }

        target_modules = ["query", "value"]
        lora_A_dict = {module: [] for module in target_modules}
        lora_B_dict = {module: [] for module in target_modules}

        for name, param in self.local_model.named_parameters():
            if 'lora_A' in name or 'lora_B' in name or 'lora_route' in name or 'classifier' in name:
                lora_params['params'][name] = param.data.clone()

            for module in target_modules:
                if module in name:
                    if 'lora_A0' in name:
                        lora_A_dict[module].append(param.data.clone().cpu().numpy())
                    elif 'lora_B0' in name:
                        lora_B_dict[module].append(param.data.clone().cpu().numpy())

        param_dir = os.path.join(personal_dir, "lora_params")
        print(param_dir)
        os.makedirs(param_dir, exist_ok=True)

        for module in target_modules:
            if lora_A_dict[module]:  
                np.save(os.path.join(param_dir, f'{module}_lora_A_client_{self.client_id}_{round_id}.npy'), np.array(lora_A_dict[module]))
            if lora_B_dict[module]: 
                np.save(os.path.join(param_dir, f'{module}_lora_B_client_{self.client_id}_{round_id}.npy'), np.array(lora_B_dict[module]))

        return lora_params


class Server:
    def __init__(self, clients_num: int, aggregation_choice: str, args=None, device: str = "cuda"):
        self.clients_num = clients_num
        self.device = device
        self.lora_client_map = None
        self.aggregation_choice = aggregation_choice  
        if args is not None:
            self.subspace_rank = args.subspace_rank
            self.diff_lambda = args.diff_lambda
            self.topk = args.topk
        self.log_flag=True
        self.personal_dir = None
        self.current_epoch = None

    def aggregation_warmup(self, route_aggregation: bool, params: List, lora_client_map=None) -> List[Dict]:
        gpu_params = [
            {k: v.to(self.device) for k, v in client_params.items()}
            for client_params in params
        ]

        num_clients = len(gpu_params)
        aggregated_results = [{} for _ in range(num_clients)]

        final_warmup_round = lora_client_map is not None

        if final_warmup_round:
            self.lora_client_map = lora_client_map
            print("Final warmup round, preparing transition to clustered LoRA")

            for client_idx in range(num_clients):
                for param_name, param_value in gpu_params[client_idx].items():
                    aggregated_results[client_idx][param_name] = param_value

            client_to_group = {}
            for group_idx, clients in lora_client_map.items():
                for client in clients:
                    client_to_group[client] = int(group_idx)

            for group_idx, group_clients in lora_client_map.items():
                group_idx = int(group_idx)

                if not group_clients:
                    continue

                print(f"Processing group {group_idx} with clients {group_clients}")

                valid_clients = [c for c in group_clients if c < num_clients]

                if not valid_clients:
                    continue

                for base_param_name in list(gpu_params[0].keys()):
                    if 'lora_A0' in base_param_name or 'lora_B0' in base_param_name:
                        target_param_name = base_param_name.replace('0', str(group_idx))

                        try:
                            stacked_params = torch.stack([
                                gpu_params[i][base_param_name]
                                for i in valid_clients if base_param_name in gpu_params[i]
                            ]).to(self.device)

                            if stacked_params.size(0) > 0:
                                avg_param = stacked_params.mean(dim=0)

                                for client_idx in group_clients:
                                    if client_idx < num_clients:
                                        aggregated_results[client_idx][target_param_name] = avg_param
                        except Exception as e:
                            print(f"Error aggregating {base_param_name} for group {group_idx}: {e}")
        else:
            for client_idx in range(num_clients):
                for param_name, param_value in gpu_params[client_idx].items():
                    if 'lora_A' in param_name or 'lora_B' in param_name or 'lora_route' in param_name:
                        aggregated_results[client_idx][param_name] = param_value

        return aggregated_results
    
    def aggregation(self, route_aggregation: bool, params: List, lora_client_map=None, personal_dir=None) -> List[Dict]:
        if lora_client_map is not None:
            self.lora_client_map = lora_client_map

        # if self.lora_client_map is None:
        #     raise ValueError("lora_client_map must be provided for aggregation after warmup phase")
        # make choice for aggregation method, and call corresponding aggregation function to aggregtaion/
        if self.aggregation_choice == 'router_avg':
            from aggregation.router_avg import Router_Avg
            return Router_Avg(self, route_aggregation=True, params=params, lora_client_map=self.lora_client_map)
        elif self.aggregation_choice == 'fedavg':
            from aggregation.fedavg import FedAvg
            return FedAvg(self, params=params)
        elif self.aggregation_choice == 'global_avg':
            from aggregation.global_avg import Global_Avg
            return Global_Avg(self, route_aggregation=True, params=params, lora_client_map=self.lora_client_map)
        elif self.aggregation_choice == 'fedsa':
            from aggregation.fedsa_lora import Global_A_Avg
            return Global_A_Avg(self, route_aggregation=True, params=params, lora_client_map=self.lora_client_map)
            # return self.fedsa_aggregation(route_aggregation, params)
        elif self.aggregation_choice == 'only_B_avg':
            from aggregation.anti_fedsa_lora import Global_B_Avg
            return Global_B_Avg(self, route_aggregation=True, params=params, lora_client_map=self.lora_client_map)
        elif self.aggregation_choice == 'diff_rank':
            from aggregation.diff_rank_avg import DiffRank_B_Avg
            return DiffRank_B_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'only_rank':
            from aggregation.only_rank_avg import OnlyRank_B_Avg
            return OnlyRank_B_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'only_important':
            from aggregation.only_important import OnlyImportant_B_Avg
            return OnlyImportant_B_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'router_rank':
            if personal_dir is not None:
                self.personal_dir = personal_dir
            else:
                raise ValueError(f"We dont have personal dir!")
            from aggregation.router_rank import Router_Rank_Avg
            return Router_Rank_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'reweightA_rank':
            if personal_dir is not None:
                self.personal_dir = personal_dir
            else:
                raise ValueError(f"We dont have personal dir!")
            from aggregation.reweight_rank import ReweightARank_B_Avg
            return ReweightARank_B_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'reweightB_rank':
            if personal_dir is not None:
                self.personal_dir = personal_dir
            else:
                raise ValueError(f"We dont have personal dir!")
            from aggregation.reweight_rank import ReweightBRank_B_Avg
            return ReweightBRank_B_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'cluster_rank':
            if personal_dir is not None:
                self.personal_dir = personal_dir
            else:
                raise ValueError(f"We dont have personal dir!")
            from aggregation.cluster_rank import ClusterRank_B_Avg
            return ClusterRank_B_Avg(self, route_aggregation=True, params=params)
        elif self.aggregation_choice == 'aggA_fig':
            from aggregation.AggA_fig import Agg_A_Avg
            return Agg_A_Avg(self, route_aggregation=True, params=params, lora_client_map=self.lora_client_map)
        elif self.aggregation_choice == 'aggB_fig':
            from aggregation.AggB_fig import Agg_B_Avg
            return Agg_B_Avg(self, route_aggregation=True, params=params, lora_client_map=self.lora_client_map)
        else:
            raise ValueError(f"Unknown aggregation choice: {self.aggregation_choice}")

    
        
        


def load_B_only(proj_type, client_id, round_id, base_dir="./"):
    file_path = os.path.join(base_dir, f"{proj_type}_lora_B_client_{client_id}_{round_id}.npy")
    B = np.load(file_path).astype(np.float32)
    gc.collect()
    return B


def compute_lora_client_map(clients, round_idx, personal_dir="./", max_clusters=10, local_method='fedlease'):
    print("Computing LoRA client map based on B matrix similarity...")
    
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    
    proj_types = ["query", "value"]
    # make choice for local method to compute lora client map, the key num dicides the number of lora
    if local_method == 'fedlease':
        from local.fedlease_mapping import compute_fedlease_lora_map
        return compute_fedlease_lora_map(clients, round_idx, personal_dir, max_clusters)
    elif local_method == 'fedalt':
        from local.fedalt_mapping import compute_fedalt_lora_map
        return compute_fedalt_lora_map(clients, round_idx, personal_dir)
    elif local_method == 'feddpa':
        # 返回{0; list(range(len(clients)))}的dictionary，和2个cluster
        return {0: list(range(len(clients)))}, 2
    elif local_method == 'single-lora':
        return {0: list(range(len(clients)))}, 1
    elif local_method == 'ffa':
        return {0: list(range(len(clients)))}, 1
    else:
        raise ValueError(f"Unknown local_method: {local_method}")


# the gate of the local training process
def Local_Training_Init(
    client,
    clients = None,
    lr = None,
    local_epochs = None,
    batch_size = None,
    lora_client_map = None,
    local_method = None,
    round_idx = None
):
    if local_method == 'feddpa':
        # added by feddpa : %2!=0: local client map = {0:[0,1,2,3]}, @2==0local client map = {1:[0,1,2,3]}
        if round_idx %2 !=0:
            lora_client_map = {0: list(range(len(clients)))}
        else:
            lora_client_map = {1: list(range(len(clients)))}
        client.local_training(lr=lr, epochs=local_epochs, batch_size=128, 
                            lora_client_map=lora_client_map)
    elif local_method == 'ffa':
        client.local_training(lr=lr, epochs=local_epochs, batch_size=128, 
                            lora_client_map=lora_client_map, freezeA=True)
    elif local_method == 'single-lora':
        client.output_file=f"{client.cache_path}/temp_train_output"
        client.local_training(lr=lr, epochs=local_epochs, batch_size=128, 
                            lora_client_map=lora_client_map)
    else:
        client.local_training(lr=lr, epochs=local_epochs, batch_size=128, 
                            lora_client_map=lora_client_map)


def train_federated(
    dummy,
    clients,
    server,
    global_rounds,
    local_epochs,
    output_dir,
    lr=3e-4,
    round_warmup=1,
    max_clusters=10,
    task_info=None,
    client_datasets=None,
    local_method=None,
    aggregation_choice=None,
    args=None
):
    import os
    import json
    import datetime
    from tqdm import tqdm
    
    personal_dir = os.path.join(output_dir, "proposed_m2")
    os.makedirs(personal_dir, exist_ok=True)
    
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_file = os.path.join(personal_dir, "training_log.txt")
    with open(log_file, "w") as f:
        f.write(f"[{current_time}] Starting Federated Training with Dummy Client\n")
        f.write(f"Total Rounds: {global_rounds}, Local Epochs: {local_epochs}, Warmup Rounds: {round_warmup}\n")
        f.write("-" * 50 + "\n")
    
    warmup_clients = clients
    
    all_client_scores = {client.client_id: [] for client in warmup_clients}
    
    lora_client_map = None
    saved_params = None
    optimal_n_clusters = None
    clustered_clients = None
    aggregated_params = None
    
    for round_idx in tqdm(range(global_rounds), desc="Global Rounds"):
        server.current_epoch = round_idx
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_file, "a") as f:
            f.write(f"\n[{current_time}] Starting Global Round {round_idx + 1}/{global_rounds}\n")
        
        print(f"\nGlobal Round {round_idx + 1}/{global_rounds}")
        
        if round_idx < round_warmup:
            print(f"Running warmup phase (round {round_idx+1}/{round_warmup})")
            
            with open(log_file, "a") as f:
                f.write("Starting dummy client warmup\n")
            
            dummy.load_model()
            dummy.local_training(lr=lr, epochs=local_epochs, batch_size=128)
            dummy.unload_model()
            
            client_params = []
            for client in tqdm(warmup_clients, desc="Client Training (Warmup)"):
                with open(log_file, "a") as f:
                    f.write(f"Training Warmup Client {client.client_id} ({client.task_name})...\n")
                
                client.load_model()
                if round_idx > 0 and aggregated_params is not None:
                    client.load_params(aggregated_params[client.client_id])
                
                client.local_training(lr=lr, epochs=local_epochs, batch_size=128)
                params = client.get_lora_params_and_save_by_module(round_id=round_idx, personal_dir=personal_dir)
                client_params.append(params['params'])
                
                if (round_idx + 1) == round_warmup:
                    if saved_params is None:
                        saved_params = {}
                    saved_params[client.client_id] = params['params']
                
                client.unload_model()
            
            with open(log_file, "a") as f:
                f.write("Starting Server Aggregation (Warmup)...\n")
            
            agg_lora_client_map = None
            if (round_idx + 1) == round_warmup:
                with open(log_file, "a") as f:
                    f.write("Computing LoRA client mapping for clustering\n")
                
                lora_client_map, optimal_n_clusters = compute_lora_client_map(
                    warmup_clients, 
                    round_idx, 
                    personal_dir,
                    max_clusters=max_clusters,
                    local_method=local_method
                )
                agg_lora_client_map = lora_client_map
                
                with open(log_file, "a") as f:
                    f.write(f"LoRA client mapping computed: {lora_client_map}\n")
                    f.write(f"Optimal number of clusters: {optimal_n_clusters}\n")
                
                if task_info is not None and client_datasets is not None:
                    clustered_clients = []
                    for client_id in range(len(warmup_clients)):
                        client_task = task_info[client_id]["task_name"]
                        num_labels = task_info[client_id]["num_labels"]
                        
                        client_cluster = None
                        for cluster_id, cluster_clients in lora_client_map.items():
                            if client_id in cluster_clients:
                                client_cluster = int(cluster_id)
                                break
                        
                        if client_cluster is None:
                            print(f"Warning: Client {client_id} not found in any cluster. Assigning to cluster 0.")
                            client_cluster = 0
                        
                        client = Client(
                            client_id=client_id,
                            task_name=client_task,
                            tokenizer=warmup_clients[client_id].tokenizer,
                            model_name=warmup_clients[client_id].model_name,
                            num_clients=len(warmup_clients),
                            rank=8,
                            lora_n=optimal_n_clusters,
                            adaptive=True,  
                            cache_path=output_dir,
                            idx=client_cluster 
                        )
                        
                        client.set_dataset(client_datasets[client_id], num_labels)
                        
                        clustered_clients.append(client)
                    
                    clients = clustered_clients
                    
                    server = Server(clients_num=len(clients), aggregation_choice=aggregation_choice, args=args)
                    
                    with open(log_file, "a") as f:
                        f.write(f"Initialized {len(clients)} clustered clients with {optimal_n_clusters} LoRA modules\n")
            
            aggregated_params = server.aggregation_warmup(
                route_aggregation=True,
                params=client_params,
                lora_client_map=agg_lora_client_map
            )
            
            if (round_idx + 1) % 1 == 0:
                with open(log_file, "a") as f:
                    f.write(f"Performing warmup evaluation at round {round_idx + 1}\n")
                
                print(f"\nWarmup Round {round_idx + 1} Evaluation Scores:")
                round_scores = {}
                
                for client in warmup_clients:
                    client_id = client.client_id
                    client.load_model()
                    client.load_params(aggregated_params[client_id])
                    
                    metrics = client.evaluate_model()
                    all_client_scores[client_id].append(metrics)
                    round_scores[client_id] = metrics
                    
                    client.unload_model()
                
                summary_file = os.path.join(personal_dir, f"round_summary_{round_idx+1}.json")
                with open(summary_file, 'w') as f:
                    json.dump(round_scores, f, indent=2)
        
        else:
            print(f"Running clustered training phase (round {round_idx+1-round_warmup}/{global_rounds-round_warmup})")
            
            if clients is None:
                with open(log_file, "a") as f:
                    f.write("ERROR: Clustered clients not initialized. This should not happen.\n")
                raise RuntimeError("Clustered clients not initialized")
            
            if round_idx == round_warmup:
                # added by feddpa : local client map = {0:[0,1,2,3]}
                with open(log_file, "a") as f:
                    f.write("Transitioning from warmup to clustered training\n")
                    f.write(f"LoRA client mapping: {lora_client_map}\n")
                
                for client in clients:
                    client.load_model()
                    
                    if client.client_id in saved_params:
                        warmed_params = {}
                        client_group = client.idx #need added
                        
                        for name, param in saved_params[client.client_id].items():
                            if 'lora_A0' in name and client_group is not None:
                                new_name = name.replace('lora_A0', f'lora_A{client_group}')
                                warmed_params[new_name] = param
                            elif 'lora_B0' in name and client_group is not None:
                                new_name = name.replace('lora_B0', f'lora_B{client_group}')
                                warmed_params[new_name] = param
                            elif 'lora_route' in name:
                                continue
                            else:
                                warmed_params[name] = param
                        
                        client.local_model.load_state_dict(warmed_params, strict=False)
                    
                    client.unload_model()
            
            client_params = []
            for client in tqdm(clients, desc="Client Training (Clustered)"):
                with open(log_file, "a") as f:
                    f.write(f"Training Clustered Client {client.client_id} ({client.task_name})...\n")
                
                client.load_model()
                if round_idx > round_warmup and round_warmup > 0:
                    client.load_params(aggregated_params[client.client_id])
                
                Local_Training_Init(client, clients=clients, lr=lr, local_epochs=local_epochs, 
                                    batch_size=128, lora_client_map=lora_client_map, local_method=local_method, round_idx=round_idx)

                params = client.get_lora_params()
                client_params.append(params['params'])
                
                client.unload_model()
            
            with open(log_file, "a") as f:
                f.write("Starting Server Aggregation (Clustered)...\n")
            # added by feddpa : local client map = {0:[0,1,2,3]}            
            aggregated_params = server.aggregation(
                route_aggregation=True,
                params=client_params,
                lora_client_map=lora_client_map,
                personal_dir=personal_dir
            )
            
            if (round_idx + 1) % 1 == 0:
                with open(log_file, "a") as f:
                    f.write(f"Performing clustered evaluation at round {round_idx + 1}\n")
                
                print(f"\nClustered Round {round_idx + 1} Evaluation Scores:")
                round_scores = {}
                
                for client in clients:
                    client_id = client.client_id
                    client.load_model()
                    client.load_params(aggregated_params[client_id])
                    
                    metrics = client.evaluate_model()
                    all_client_scores[client_id].append(metrics)
                    round_scores[client_id] = metrics
                    
                    client.unload_model()
                
                summary_file = os.path.join(personal_dir, f"round_summary_{round_idx+1}.json")
                with open(summary_file, 'w') as f:
                    json.dump(round_scores, f, indent=2)
        
        with open(log_file, "a") as f:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{current_time}] Completed Global Round {round_idx + 1}/{global_rounds}\n")
            f.write("-" * 50 + "\n")
    
    with open(os.path.join(personal_dir, "training_history.json"), 'w') as f:
        json.dump({
            "client_scores": all_client_scores,
            "optimal_n_clusters": optimal_n_clusters,
            "lora_client_map": {str(k): v for k, v in lora_client_map.items()} if lora_client_map else None
        }, f, indent=2)
    
    return all_client_scores

def check_for_epochs(local_epochs, global_rounds, local_method):
    if local_method == 'feddpa':
        # print("Warning: For 'feddpa' aggregation, local_epochs is set to 1. Overriding the provided value.")
        return global_rounds*2, 1
    else:
        return global_rounds, local_epochs
    
def generate_output_dir(args, base_dir="./output", client_num=16, aggregation_choice="router_avg", local_method="fedlease", round_warmup=5, lr=3e-3):
    output_dir = base_dir + f"{client_num}"
    output_dir = os.path.join(output_dir, f"{aggregation_choice}")
    output_dir = os.path.join(output_dir, f"{local_method}_{round_warmup}_lr{lr}_epochs{args.global_rounds}_beta{args.beta}")
    if aggregation_choice in ['diff_rank', 'only_rank']:
        output_dir = os.path.join(output_dir, f"diff_lambda{args.diff_lambda}_subspace_rank{args.subspace_rank}")
    if aggregation_choice in ['router_rank']:
        output_dir = os.path.join(output_dir, f"diff_lambda{args.diff_lambda}_subspace_rank{args.subspace_rank}_topk{args.topk}")
    return output_dir

def main():
    from args import parse_args
    args = parse_args()
    args = setup_device(args)
    # 根据args.task_nums生成task_name_list
    # 如果task nums=8，则生成["sst2", "sst2", "sst2", "sst2", "qnli", "qnli", "qnli", "qnli"]
    # 顺序一定先sst2分配完再qnli，再mrpc，再qqp
    task_name_list = []
    # ------GLUE--------
    # task_pool = ["sst2", "qnli", "mrpc", "qqp", "rte", "mnli"]
    # task_pool = ["sst2", "qnli", "mrpc", "qqp"]
    # ------GSM8k--------
    task_pool = ["gsm8k"]

    num_per_task = args.task_nums // len(task_pool)
    for task in task_pool:
        task_name_list.extend([task] * num_per_task)
    # ------GLUE--------
    # model_name = "roberta-large"  
    # output_dir = f"./output/roberta_large_multi_task_federated"
    # ------GSM8k---------
    model_name = "roberta-large"
    output_dir = f"./output/llama_3B_multi_task_federated"
    client_num = len(task_name_list)
    global_rounds = args.global_rounds
    alpha = 100000
    train_samples_per_client = 1000
    test_samples_per_client = 200
    max_clusters = 2 

    # for baseline
    aggregation_choice = args.aggregation
    local_method = args.local_method
    round_warmup = args.round_warmup
    lr = args.lr

    global_rounds, local_epochs = check_for_epochs(args.local_epochs, global_rounds, args.local_method)

    print(f"Using aggregation={aggregation_choice}, local_method={local_method}, round_warmup={round_warmup}")
 
    print(f"Running federated learning with multi-task datasets: {task_name_list}")
    print(f"Number of clients: {client_num}")
    
    print(f"Running federated learning with multi-task datasets: {task_name_list}")
    print(f"Number of clients: {client_num}")

    output_dir = generate_output_dir(args, base_dir=output_dir, client_num=client_num, aggregation_choice=aggregation_choice, local_method=local_method, round_warmup=round_warmup, lr=lr)
    os.makedirs(output_dir, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    client_datasets, task_info = partition_multi_task_dataset(
        task_name_list=task_name_list,
        tokenizer=tokenizer,
        alpha=alpha,
        beta=args.beta,
        train_samples_per_client=train_samples_per_client,
        test_samples_per_client=test_samples_per_client,
        seed=42
    )
    
    dummy_task = task_name_list[0]
    dummy_num_labels = task_info[0]["num_labels"]
    
    dummy = WarmupClient(
        client_id=client_num,
        task_name=dummy_task,
        tokenizer=tokenizer,
        model_name=model_name,
        num_clients=client_num,
        rank=8,
        cache_path=output_dir
    )
    dummy.set_dataset(client_datasets[0], dummy_num_labels)
    
    warmup_clients = []
    for client_id in range(client_num):
        client_task = task_info[client_id]["task_name"]
        num_labels = task_info[client_id]["num_labels"]
        
        client = WarmupClient(
            client_id=client_id,
            task_name=client_task,
            tokenizer=tokenizer,
            model_name=model_name,
            num_clients=client_num,
            rank=8,
            cache_path=output_dir
        )
        client.set_dataset(client_datasets[client_id], num_labels)
        warmup_clients.append(client)
    
    warmup_server = Server(clients_num=len(warmup_clients), aggregation_choice=aggregation_choice, args=args)
    
    train_result = train_federated(
        dummy=dummy,
        clients=warmup_clients,
        server=warmup_server,
        global_rounds=global_rounds,
        local_epochs=local_epochs,
        output_dir=output_dir,
        lr=lr,
        round_warmup=round_warmup,
        max_clusters=max_clusters,
        task_info=task_info,
        client_datasets=client_datasets, 
        local_method=local_method,
        aggregation_choice=aggregation_choice,
        args=args
    )
    
    print("\nTraining completed!")
    print("Final Evaluation Scores for each client:", train_result)


if __name__ == "__main__":
    main()

