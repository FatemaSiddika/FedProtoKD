import copy
import sys
import time
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import random
from pathlib import Path
import torch.nn.functional as F
import torch.utils.data as data
from torch.utils.data import Subset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from lib.models.resnet import BasicBlock
from copy import deepcopy
import gc

def compute_classwise_min_max_gaps(global_aggr_proto):
    # Initialize a dictionary to store the minimum and maximum distances for each class
    min_gap = {k: torch.tensor(float('inf')) for k in global_aggr_proto.keys()}
    max_gap = {k: torch.tensor(float('-inf')) for k in global_aggr_proto.keys()}
    
    # Iterate through each class pair (k1, k2) to calculate the distance
    for k1 in global_aggr_proto.keys():
        for k2 in global_aggr_proto.keys():
            if k1 > k2:
                # Calculate L2 norm (distance) between prototypes of class k1 and k2
                dis = torch.norm(global_aggr_proto[k1] - global_aggr_proto[k2], p=2)
                
                # Update the minimum and maximum gaps for both classes
                min_gap[k1] = torch.min(min_gap[k1], dis)
                min_gap[k2] = torch.min(min_gap[k2], dis)
                max_gap[k1] = torch.max(max_gap[k1], dis)
                max_gap[k2] = torch.max(max_gap[k2], dis)

    # Find the global minimum and maximum gap across all classes
    min_of_min_gap = torch.min(torch.stack(list(min_gap.values())))
    max_of_min_gap = torch.max(torch.stack(list(min_gap.values())))

    # Handle large gaps (set gaps larger than a threshold to the max gap)
    for i in max_gap.keys():
        if max_gap[i] > torch.tensor(1e8):
            max_gap[i] = max_of_min_gap

    # Handle large gaps (set gaps larger than a threshold to the minimum gap)
    for i in min_gap.keys():
        if min_gap[i] > torch.tensor(1e8):
            min_gap[i] = min_of_min_gap

    # Convert tensors to Python values
    min_gap = {k: v.item() for k, v in min_gap.items()}
    max_gap = {k: v.item() for k, v in max_gap.items()}
    min_of_min_gap = min_of_min_gap.item()
    max_of_min_gap = max_of_min_gap.item()

    # Print class-wise minimum and maximum distances
    # print('Class-wise minimum distances:', min_gap)
    # print('\n\nClass-wise maximum distances:', max_gap)
    
    # Print global minimum and maximum distances
    print('min of min_gap:', min_of_min_gap)
    print('max of min_gap:', max_of_min_gap)

    return min_gap, max_gap, min_of_min_gap, max_of_min_gap 

def compute_classwise_min_gaps(one_clients_proto):
    """Compute the pairwise prototype distances and find the minimum for each class."""
    min_gap = {k: torch.tensor(float('inf')) for k in one_clients_proto.keys()}

    # Iterate through each class pair (k1, k2) within one client
    for k1 in one_clients_proto.keys():
        for k2 in one_clients_proto.keys():
            if k1 > k2:
                # Calculate L2 norm (distance) between prototypes of class k1 and k2
                dis = torch.norm(one_clients_proto[k1] - one_clients_proto[k2], p=2)
                # Update the minimum gap for both classes
                min_gap[k1] = torch.min(min_gap[k1], dis)
                min_gap[k2] = torch.min(min_gap[k2], dis)

    max_of_min_gap = torch.max(torch.stack(list(min_gap.values())))

    return min_gap, max_of_min_gap

def find_max_of_min_gaps_across_clients(local_protos_dict):
    """Find the maximum of the minimum gaps for each class across all clients."""
    # Dictionary to store the minimum gaps for each class across all clients
    global_min_gap = {}

    # Iterate through each client and calculate min gaps
    for client_idx, local_protos in local_protos_dict.items():
        client_min_gaps, max_of_min_gap = compute_classwise_min_gaps(local_protos)

        # For each class in the client, update the global min gap
        for class_label, min_gap in client_min_gaps.items():
            if class_label not in global_min_gap:
                global_min_gap[class_label] = []

            # Append the minimum gap of this class from this client
            global_min_gap[class_label].append(min_gap)

    # Now find the max of the minimum gaps for each class across all clients
    max_of_min_gaps = {class_label: max(global_min_gap[class_label]) for class_label in global_min_gap}

    return max_of_min_gaps

def aggregate_logits(local_logits, num_classes):

    aggregated_logits = {}
    
    # Step 1: Collect logits for each sample from all clients
    for logit in local_logits:
        for key, value in logit.items():
            if key in aggregated_logits:
                aggregated_logits[key].extend(value)
            else:
                aggregated_logits[key] = value
    
    final_logits = []
    for key, values in aggregated_logits.items():
        # Step 2: Stack logits into a single tensor for variance calculation
        values = torch.stack([torch.tensor(v, dtype=torch.float32) for v in values])

        # Step 3: Calculate variance across clients for each sample
        logits_var = torch.var(values, dim=0, unbiased=False)

        # Step 4: Compute the weights based on the variance
        total_var = torch.sum(logits_var)
        weights = logits_var / total_var

        # Step 5: Aggregate the logits using the weights
        weights_expanded = weights.unsqueeze(0).expand_as(values)
        weighted_logits = weights_expanded * values
        aggregated_logit = torch.sum(weighted_logits, dim=0)

        final_logits.append(aggregated_logit)

    #Calculate and print class label distribution in global_logits
    class_counts = {i: 0 for i in range(num_classes)}
    for logits in final_logits:
        class_label = torch.argmax(logits).item()
        class_counts[class_label] += 1

    # print("Class label distribution in global_logits:")
    # for class_label, count in class_counts.items():
    #     print(f"Class {class_label}: {count} samples")
    # print(f'Global Logits: {len(final_logits)}')

    return final_logits

# proto_aggregation_kdhtfl
def proto_aggregation_kdhtfl(local_protos_list, dataset_sizes, hypernetwork=None):
    agg_protos_label = dict()
    total_sizes_per_class = dict()
    num_clients_per_class = dict()

    # Step 1: Initialize structures and calculate total dataset sizes per class
    for idx, local_protos in local_protos_list.items():
        for label, proto in local_protos.items():
            if label not in total_sizes_per_class:
                total_sizes_per_class[label] = 0
                agg_protos_label[label] = torch.zeros_like(proto)
                num_clients_per_class[label] = 0

            total_sizes_per_class[label] += dataset_sizes[idx][label]
            num_clients_per_class[label] += 1

    # Step 2: Calculate the weighted sum of prototypes
    for idx, local_protos in local_protos_list.items():
        for label, proto in local_protos.items():
            size = dataset_sizes[idx][label]
            agg_protos_label[label] += size * proto

    # Step 3: Calculate the final aggregated prototypes
    final_agg_protos = {}
    for label in agg_protos_label.keys():
        weighted_sum = agg_protos_label[label]
        total_size = total_sizes_per_class[label]
        num_clients = num_clients_per_class[label]

        # Apply the equation: P^{t,j} = (1 / |C_j|) * (weighted_sum / total_size)
        final_proto = (1 / num_clients) * (weighted_sum / total_size)
        
        # Step 4: Apply hypernetwork adjustment if available
        if hypernetwork is not None:
            adjustment = hypernetwork(final_proto)
            final_proto = final_proto + adjustment

        final_agg_protos[label] = final_proto

    return final_agg_protos

              
#####################################################################################################################
# Logits and Prototype Rank aggregation
#####################################################################################################################


# Function to calculate logits-based ranks
def rank_clients_by_variance(local_logits):
    client_variances = {}

    for client_idx, logit in enumerate(local_logits):
        client_variances[client_idx] = []
        for key, value in logit.items():
            values = torch.stack([torch.tensor(v, dtype=torch.float32) for v in value])
            logits_var = torch.var(values, dim=0, unbiased=False)
            total_var = torch.sum(logits_var).item()
            client_variances[client_idx].append(total_var)

    averaged_variances = {client_idx: sum(vars_list) / len(vars_list)
                          for client_idx, vars_list in client_variances.items()}

    ranked_clients = sorted(averaged_variances.items(), key=lambda item: item[1], reverse=True)
    client_ranks = {rank+1: (client_idx, var_value) for rank, (client_idx, var_value) in enumerate(ranked_clients)}

    return client_ranks

# Function to calculate prototype-based ranks
def rank_clients_by_classwise_variance(local_protos_dict, num_class_in_system):
    classwise_client_variances = {i: {} for i in range(num_class_in_system)}

    for client_idx, local_protos in local_protos_dict.items():
        for label, proto in local_protos.items():
            variance = torch.var(proto).item()
            classwise_client_variances[label][client_idx] = variance

    classwise_client_ranks = {}
    for class_label, client_variances in classwise_client_variances.items():
        ranked_clients = sorted(client_variances.items(), key=lambda item: item[1], reverse=True)
        classwise_client_ranks[class_label] = {rank+1: (client_idx, var_value) for rank, (client_idx, var_value) in enumerate(ranked_clients)}

    return classwise_client_ranks

# Function to combine logits and prototype ranks for weighted aggregation
def combined_weighted_aggregate_prototypes(args, local_protos_list, local_logits):

    num_class_in_system = args.num_classes
    if args.IsSimpleAvgAggregation:
        # If simple average aggregation is requested, return the simple average
        agg_protos_label = {i: torch.zeros_like(next(iter(local_protos_list[0].values()))) for i in range(num_class_in_system)}
        class_counts = {i: 0 for i in range(num_class_in_system)}
        
        # Calculate the simple average
        for client_idx, local_protos in local_protos_list.items():
            for label, proto in local_protos.items():
                agg_protos_label[label] += proto
                class_counts[label] += 1
        
        # Normalize by the number of clients contributing to each class
        for label in agg_protos_label.keys():
            agg_protos_label[label] /= class_counts[label]
        
        return agg_protos_label

    # Otherwise, perform weighted aggregation

    logits_ranks = rank_clients_by_variance(local_logits)
    proto_ranks = rank_clients_by_classwise_variance(local_protos_list, num_class_in_system)

    agg_protos_label = {i: torch.zeros_like(next(iter(local_protos_list[0].values()))) for i in range(num_class_in_system)}

    for class_label in range(num_class_in_system):
        total_weight = 0
        client_weights = {}
        
        for rank, (client_idx, proto_var) in proto_ranks[class_label].items():
            if args.IsLogitsApply:
                # If logits_ranks is provided, combine logits and prototype ranks
                logits_var = logits_ranks[rank][1]
                combined_weight = args.RankAlpha * logits_var + (1 - args.RankAlpha) * proto_var
            else:
                # If logits_ranks is not provided, use only the prototype ranks
                combined_weight = proto_var
            
            client_weights[client_idx] = combined_weight
            total_weight += combined_weight
        
        for client_idx, combined_weight in client_weights.items():
            weight = combined_weight / total_weight if total_weight != 0 else 1.0 / len(client_weights)
            agg_protos_label[class_label] += weight * local_protos_list[client_idx][class_label]

    return agg_protos_label

def compare_prototype_aggregation(global_prototype_dynamic, global_prototype_weighted, num_classes):
    differences = {}
    mean_differences = {}
    sum_differences = {}
    
    for class_label in range(num_classes):
        
        # Check if the class_label exists in both dictionaries


        if class_label not in global_prototype_weighted:
            print(f"Warning: Class {class_label} is missing in global_prototype_weighted sets.")
            continue

        if class_label not in global_prototype_dynamic:
            print(f"Warning: Class {class_label} is missing in global_prototype_dynamic sets.")
            continue


        # Check if either prototype is None or empty
        if global_prototype_dynamic[class_label] is None or global_prototype_weighted[class_label] is None:
            print(f"Warning: Prototype for class {class_label} is None.")
            continue

        if global_prototype_dynamic[class_label].nelement() == 0 or global_prototype_weighted[class_label].nelement() == 0:
            print(f"Warning: Prototype for class {class_label} is empty.")
            continue

        difference = global_prototype_weighted[class_label] - global_prototype_dynamic[class_label]
        differences[class_label] = difference
        
        mean_differences[class_label] = torch.mean(difference).item()
        sum_differences[class_label] = torch.sum(difference).item()

    overall_mean_difference = sum(mean_differences.values()) / num_classes
    overall_sum_difference = sum(sum_differences.values())

    print("Mean Differences per Class:", mean_differences)
    print("Sum Differences per Class:", sum_differences)

    return differences, mean_differences, sum_differences, overall_mean_difference, overall_sum_difference

def proto_aggregation_base(args, local_protos, dataset_sizes, global_dim):

    agg_protos_label = dict()
    total_sizes_per_class = dict()
    num_clients_per_class = dict()
    aligners = {}  # Store aligners for each dimension change

    # Step 1: Initialize structures and calculate total dataset sizes per class
    for idx, local_protos_dict in local_protos.items():
        if not local_protos_dict:  # Check if the client provided empty prototypes
            print(f"Warning: Client {idx} provided empty prototypes.")
            continue

        for label, proto in local_protos_dict.items():
            proto_dim = proto.shape[-1]

            if label not in total_sizes_per_class:
                total_sizes_per_class[label] = 0
                agg_protos_label[label] = torch.zeros(global_dim).to(args.device)
                num_clients_per_class[label] = 0
                
            if label in dataset_sizes[idx]:
                total_sizes_per_class[label] += dataset_sizes[idx][label]
                agg_protos_label[label] += dataset_sizes[idx][label] * proto
                num_clients_per_class[label] += 1
  
    final_agg_protos = {}
    for label in agg_protos_label.keys():
        
        weighted_sum = agg_protos_label[label]
        total_size = total_sizes_per_class[label]
        num_clients = num_clients_per_class[label]

        if total_size > 0 and num_clients > 0:
            final_agg_protos[label] = (1 / num_clients) * (weighted_sum / total_size)

    del agg_protos_label, total_sizes_per_class, num_clients_per_class, aligners
    torch.cuda.empty_cache()
    gc.collect()

    return final_agg_protos


# calculate min margin for each class, then find out the max values of those min values across all class.
def global_protos_max_min_gap(args, global_protos):
    min_gap = None
    max_gap = None
    gap = torch.ones(args.num_classes, device=args.device) * 1e9
    for k1 in global_protos.keys():
        for k2 in global_protos.keys():
            if k1 > k2:
                dis = torch.norm(global_protos[k1] - global_protos[k2], p=2)
                gap[k1] = torch.min(gap[k1], dis)
                gap[k2] = torch.min(gap[k2], dis)
                
    min_gap = torch.min(gap)
    for i in range(len(gap)):
        if gap[i] > torch.tensor(1e8, device=args.device):
            gap[i] = min_gap
    max_gap = torch.max(gap)
    return min_gap, max_gap, gap



