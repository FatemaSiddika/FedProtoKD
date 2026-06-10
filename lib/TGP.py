import sys
import os
import copy
import time
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import torch.nn.functional as F
from collections import Counter
from datetime import datetime
import gc
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
import warnings
from lib.options import args_parser
from lib.utils import *
from lib.models.models import *
from lib.logits_proto_agg import *
from collections import defaultdict
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


from transformers import ViTForImageClassification, ViTModel, ViTConfig, logging
warnings.filterwarnings("ignore", message=".*weights_only=False.*", category=FutureWarning)
logging.set_verbosity_error()

def find_hard_positive_negative(distances, y_batch):
    """
    Finds the hardest positive and negative distances for each sample in the batch.

    Args:
    - distances: A distance matrix of shape [batch_size, num_classes], where each element is the distance
                 between a sample and a class prototype.
    - y_batch: The true labels of the samples in the batch. Shape: [batch_size]

    Returns:
    - hard_pos_dist: Hardest positive distance for each sample in the batch.
    - hard_neg_dist: Hardest negative distance for each sample in the batch.
    """
    batch_size = distances.size(0)
    num_classes = distances.size(1)

    # Initialize tensors for hardest positive and hardest negative distances
    hard_pos_dist = torch.zeros(batch_size).to(distances.device)
    hard_neg_dist = torch.zeros(batch_size).to(distances.device)

    for i in range(batch_size):
        # Get the true label for the current sample
        true_class = y_batch[i]

        # Hardest positive: distance to the closest prototype of the same class
        hard_pos_dist[i] = distances[i, true_class]

        # Hardest negative: distance to the closest prototype of a different class
        # Mask out the true class and find the minimum distance among the negatives
        neg_class_distances = distances[i].clone()
        neg_class_distances[true_class] = float('inf')  # Mask out the true class
        hard_neg_dist[i] = torch.min(neg_class_distances)

    return hard_pos_dist, hard_neg_dist

def track_hard_examples(local_protos, avg_protos):
    # Debugging function to track hard positive/negative examples
    hard_positives = []
    hard_negatives = []
    
    for proto, label in local_protos:
        global_proto = avg_protos[label]
        positive_distance = torch.norm(proto - global_proto).item()
        negative_distances = [torch.norm(proto - avg_protos[lbl]).item() for lbl in avg_protos.keys() if lbl != label]

        hard_positives.append(positive_distance)
        hard_negatives.append(min(negative_distances))
    
    hardest_positive = max(hard_positives)
    hardest_negative = min(hard_negatives)
    return hardest_positive, hardest_negative

def track_class_performance(preds, labels):
    # Debugging function to track performance per class
    class_performance = {}
    for label in torch.unique(labels):
        class_idxs = (labels == label).nonzero(as_tuple=True)
        class_preds = preds[class_idxs]
        class_labels = labels[class_idxs]
        class_accuracy = (class_preds == class_labels).float().mean().item()
        if class_accuracy != 0.0:
            print(f"Class {label.item()}: Accuracy: {class_accuracy}")
        class_performance[label.item()] = class_accuracy
    return class_performance

def track_class_variance(agg_protos_label):
    # Debugging function to track class variance
    variances = {}
    for label, proto in agg_protos_label.items():
        variance = torch.var(proto).item()
        variances[label] = variance
        #print(f"Class {label} Variance: {variance}")
    return variances


def visualize_prototypes(protos_dict, title="Prototypes Visualization"):
    # Stack all prototypes into one tensor for visualization
    all_protos = torch.stack([proto for proto in protos_dict.values()])
    labels = list(protos_dict.keys())

    # Ensure there are enough samples for t-SNE perplexity
    n_samples = len(all_protos)
    perplexity = min(30, n_samples - 1)  # Set perplexity smaller than the number of samples

    if n_samples < 2:
        print("Not enough prototypes to visualize.")
        return

    # Apply t-SNE to reduce dimensions to 2D for visualization
    tsne = TSNE(n_components=2, perplexity=perplexity)
    reduced_protos = tsne.fit_transform(all_protos.cpu().detach().numpy())
    
    # Plot the reduced prototypes
    plt.figure(figsize=(8, 6))
    plt.scatter(reduced_protos[:, 0], reduced_protos[:, 1], c=labels, cmap='tab10', marker='o', edgecolor='k')
    plt.colorbar()
    plt.title(title)
    plt.show()

    plt.savefig(f't-SNE_protos_{title}.png')

def global_protos_max_gap(args, global_protos):
    gap = torch.ones(args.num_classes, device=args.device) * 1e9
    for k1 in global_protos.keys():
        for k2 in global_protos.keys():
            if k1 > k2:
                dis = torch.norm(global_protos[k1] - global_protos[k2], p=2)
                gap[k1] = torch.min(gap[k1], dis)
                gap[k2] = torch.min(gap[k2], dis)
                
    min_gap = torch.min(gap)
    max_gap = torch.max(gap)
    return min_gap.item(), max_gap.item(), gap

def avg_local_protos(args, local_protos_list):
    num_class_in_system = args.num_classes
    target_dim = args.proto_comn_dim

    # Initialize aggregation storage for each class with 1D tensors
    agg_protos_label = {i: torch.zeros(target_dim).to(args.device) for i in range(num_class_in_system)}
    class_counts = {i: 0 for i in range(num_class_in_system)}

    for proto, label in local_protos_list:
        # Check if the prototype dimensions match the target dimension
        if proto.size(0) != target_dim:
            raise ValueError(f"Prototype dimension mismatch: Expected {target_dim}, got {proto.size(0)}")

        # Accumulate the prototypes for the corresponding class label
        agg_protos_label[label] += proto
        class_counts[label] += 1

    for label in agg_protos_label.keys():
        if class_counts[label] > 0:
            agg_protos_label[label] /= class_counts[label]
        else:
            agg_protos_label[label] = torch.zeros(target_dim).to(args.device)

    variances = track_class_variance(agg_protos_label)
    
    return agg_protos_label, variances

def compute_hard_contrastive_loss(hard_pos_dist, hard_neg_dist, margin):

    pos_loss = hard_pos_dist
    
    neg_loss = torch.clamp(margin - hard_neg_dist, min=0.0)
    
    hard_loss = torch.mean(pos_loss + neg_loss)
    
    return hard_loss

def TGP(args):
    PROTO = Trainable_prototypes(
        args.num_classes, 
        args.proto_comn_dim, 
        args.proto_comn_dim,
        args.device
    ).to(args.device)
    save_item(PROTO, "TGP", 'PROTO_model', args.models_save)

def update_Gen(args, local_protos_dict, local_logits):
    PROTO = load_item("TGP", 'PROTO_model', args.models_save)
    CEloss = nn.CrossEntropyLoss()
    dic_local_all_protos = {}
    local_all_protos = []
    
    for client_idx, local_protos in local_protos_dict.items():
        one_clients_proto = {}
        for label, proto in local_protos.items():
            channel_dim = proto.size(0)
            if args.proto_comn_dim != channel_dim and not args.local_learnable_layer:
                proto_aligner = AttentionProtoAligner(input_dims=channel_dim, target_dim=args.proto_comn_dim).to(args.device)
                proto = proto_aligner(proto)
                local_all_protos.append((proto, label))
            else:
                local_all_protos.append((proto, label))
                
            if label in one_clients_proto:
                one_clients_proto[label].append(proto)
            else:
                one_clients_proto[label] = proto

        dic_local_all_protos[client_idx] = one_clients_proto

    print("Visualizing initial local prototypes before training...")
    avg_global_protos, class_variances = avg_local_protos(args, local_all_protos)
    hardest_positive, hardest_negative = track_hard_examples(local_all_protos, avg_global_protos)

    min_gap, max_gap, class_wise_gap = global_protos_max_gap(args, avg_global_protos)

    print(f'Final Statistics Before Generation:')
    print(f'Hardest Positive Distance: {hardest_positive}')
    print(f'Hardest Negative Distance: {hardest_negative}')
    print(f'Min Gap Between Prototypes: {min_gap}')
    print(f'Max Gap Between Prototypes: {max_gap}')

    Gen_opt = torch.optim.SGD(PROTO.parameters(), lr=0.005)
    PROTO.train()  
    epoches = args.ACTGP_epoch
    for e in range(epoches):
        proto_loader = DataLoader(local_all_protos, batch_size=args.global_bs, drop_last=False, shuffle=True)
        loss = None
        for proto_batch, y_batch in proto_loader:
           
            proto_batch = proto_batch.to(args.device)
            y_batch = y_batch.clone().detach().type(torch.int64).to(args.device)
            proto_batch = proto_batch.view(-1, args.proto_comn_dim)

            proto_gen = PROTO(list(range(args.num_classes)))

            features_square = torch.sum(torch.pow(proto_batch, 2), dim=1, keepdim=True)
            centers_square = torch.sum(torch.pow(proto_gen, 2), dim=1, keepdim=True)
            features_into_centers = torch.matmul(proto_batch, proto_gen.T)

            dist = features_square - 2 * features_into_centers + centers_square.T
            dist = torch.sqrt(dist)

            one_hot = F.one_hot(y_batch, args.num_classes).to(args.device)
            
            if args.class_wise_margin:
                adaptive_margins = torch.tensor([min(args.margin, class_wise_gap[class_id]) for class_id in range(args.num_classes)]).to(args.device)
                adaptive_margin_tensor = one_hot * adaptive_margins.unsqueeze(0)  # Shape: [B, num_classes]
                dist = dist + adaptive_margin_tensor
                loss = CEloss(-dist, y_batch)
            else: 
                gap2 = min(max_gap, args.margin)
                dist = dist + one_hot * gap2
                loss = CEloss(-dist, y_batch)
            
            Gen_opt.zero_grad()
            if args.compute_hard_contrastive_loss:
                hard_pos_dist, hard_neg_dist = find_hard_positive_negative(dist, y_batch)
                hard_loss = compute_hard_contrastive_loss(hard_pos_dist, hard_neg_dist, min_gap)
                combined_loss = loss + 0.005 * hard_loss
                combined_loss.backward(retain_graph=True)
            else:
                loss.backward(retain_graph=True)
                
            Gen_opt.step()

        if e % 10 == 0:
            print(f'Epoch {e + 1}/{epoches}, Loss: {loss.item()}')

    save_item(PROTO, "TGP", 'PROTO_model', args.models_save)
    print(f'Server loss after final epoch: {loss.item()}')

    PROTO.eval()
    gen_global_protos = defaultdict(list)
    for class_id in range(args.num_classes):
        gen_global_protos[class_id] = PROTO(torch.tensor(class_id, device=args.device)).detach()

    save_item(gen_global_protos, "TGP", 'global_protos', args.models_save)

    final_class_variances = track_class_variance(gen_global_protos)
    final_hardest_positive, final_hardest_negative = track_hard_examples(local_all_protos, gen_global_protos)
    final_min_gap, final_max_gap, final_class_wise_gap = global_protos_max_gap(args, gen_global_protos)

    print(f'Final Statistics After Generation:')
    print(f'Hardest Positive Distance: {final_hardest_positive}')
    print(f'Hardest Negative Distance: {final_hardest_negative}')
    print(f'Min Gap Between Prototypes: {final_min_gap}')
    print(f'Max Gap Between Prototypes: {final_max_gap}')
    return min_gap, max_gap, class_wise_gap, gen_global_protos, class_variances, final_class_variances



# if __name__ == '__main__':

#     args = args_parser()
#     #exp_details(args)

#     spatial_size = [1, 1]
    
#     current_path = os.path.dirname(os.path.abspath(__file__))
#     root_path = os.path.dirname(current_path)
#     args.models_save = os.path.join(root_path, 'data','models_save', 'cifar10_2024_09_30_20_55')
#     os.makedirs(args.models_save, exist_ok=True)
#     print(f'args.models_save: {args.models_save}')

#     args.client_dataset_save_path = os.path.join(root_path, 'data', 'dataset_splits', args.dataset)
#     os.makedirs(args.client_dataset_save_path, exist_ok=True)
#     args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

#     args.curr_g_round = 5
#     local_protos = load_item("Clients", f'local_protos_{args.curr_g_round }', args.models_save)
#     local_logits = load_item("Clients", f'local_logits_{args.curr_g_round }', args.models_save)

#     print("**"*50)
#     print("Gen global proto gap:")
#     TGP(args)
#     gen_global_protos = update_Gen(args, local_protos, local_logits)

#     min_gap_g, max_gap_g, class_wise_gap = global_protos_max_gap(args, gen_global_protos)
 