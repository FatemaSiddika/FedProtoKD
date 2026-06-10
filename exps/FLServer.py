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
from copy import deepcopy
import gc
from lib.utils import load_item, save_item, load_test_dataset, get_lr_and_weight_decay, plot_prototype_distance_distribution
import os

def FedProtoKD_evaluate_clients_model(args, model, test_dataset, num_batches=1000):
    test_loader = DataLoader(test_dataset, batch_size=args.local_bs, shuffle=True)
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    test_loss = 0
    batch_count = 0

    all_labels = []
    all_preds = []
    class_distribution = Counter()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            if batch_count >= num_batches:
                break
        
            class_distribution.update(labels.cpu().numpy())
            images, labels = images.to(args.device), labels.to(args.device)
            logits_outputs,_ = model(images)
            
            loss = criterion(logits_outputs, labels)
            test_loss += loss.item()
            _, predicted = torch.max(logits_outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            batch_count += 1

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    accuracy = 100 * correct / total
    avg_loss = test_loss / batch_count
    return accuracy, avg_loss


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        return data, label, idx

def evaluate_global_model(args, model, test_dataset, num_batches=1000):
    # Create DataLoader for the test dataset
    test_loader = DataLoader(test_dataset, batch_size=args.global_bs, shuffle=True)

    model.eval()
    criterion = nn.CrossEntropyLoss().to(args.device)  # Move criterion to GPU
    correct = 0
    total = 0
    test_loss = 0
    batch_count = 0

    all_labels = []
    all_preds = []
    class_distribution = Counter()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            if batch_count >= num_batches:
                break

            # Move data to the correct device
            images, labels = images.to(args.device), labels.to(args.device)

            # Forward pass
            logits_outputs, _ = model(images)

            # Compute loss
            loss = criterion(logits_outputs, labels)
            test_loss += loss.item()

            # Compute accuracy
            _, predicted = torch.max(logits_outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            batch_count += 1

            # Collect all labels and predictions (already on CPU)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

            # Update class distribution
            class_distribution.update(labels.cpu().numpy())

    accuracy = 100 * correct / total
    avg_loss = test_loss / batch_count
    print(f'Test Loss: {avg_loss:.4f}, Test Accuracy: {accuracy:.2f}%')

    print("\nConfusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    print("\nClass Distribution in Test Set:")
    print(class_distribution)

    return accuracy, avg_loss

def proto_aggregation(local_protos_list, dataset_sizes):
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
        final_agg_protos[label] = (1 / num_clients) * (weighted_sum / total_size)

    return final_agg_protos

def aggregate_logits(args, local_logits, num_classes):
    
    aggregated_logits = {}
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

    # Calculate and print class label distribution in global_logits
    class_counts = {i: 0 for i in range(num_classes)}
    for logits in final_logits:
        class_label = torch.argmax(logits).item()
        class_counts[class_label] += 1

    return final_logits

def plot_full_scatter(
    global_plot_data, 
    models_save="", 
    round_num=0,
    title_size=22,     
    label_size=22,     
    tick_size=22,      
    legend_size=18     
):

    if not global_plot_data:
        print("No data collected for plotting.")
        return

    df = np.array(global_plot_data)
    all_conf = df[:, 0]
    all_variance = df[:, 1]
    all_client_ids = df[:, 2]

    plt.figure(figsize=(12, 7))
    plt.grid(False)
    
    unique_clients = sorted(np.unique(all_client_ids).astype(int))
    colors = plt.cm.get_cmap('tab10', len(unique_clients))
    
    correlation = np.corrcoef(all_conf, all_variance)[0, 1]

    for i, client_id in enumerate(unique_clients):
        client_mask = all_client_ids == client_id
        client_conf = all_conf[client_mask]
        client_var = all_variance[client_mask]

        plt.scatter(
            client_conf,
            client_var,
            s=12, 
            label=f'Client {client_id}',
            alpha=0.9, 
            color=colors(i)
        )
    m, c = np.polyfit(all_conf, all_variance, 1) 
    x_line = np.linspace(all_conf.min(), all_conf.max(), 100)
    y_line = m * x_line + c

    plt.plot(x_line, y_line, color='red', linewidth=2) 

    title_round_suffix = f" | Round {round_num}" if round_num > 0 else ""
    
    plt.title(
        f'Max Logit Probability vs. Client Logit Variance: Correlation {correlation:.4f}',
        fontsize=title_size 
    )
    
    # Set X and Y Label sizes
    plt.xlabel('Confidence Score (Max Probability)', fontsize=label_size)
    plt.ylabel('Intra-Logit Variance', fontsize=label_size)
    
    # EXPLICITLY CONTROL TICK SIZE (FIX)
    plt.tick_params(axis='both', which='major', labelsize=tick_size)
    
    # Layout the legend similarly to your image
    plt.legend(
        loc='upper left', 
        ncol=3, 
        fontsize=legend_size, 
        markerscale=2 
    )
    
    plt.tight_layout()
    
    # --- SAVING THE PLOT ---
    base_filename = f'confidence_vs_variance_round_{round_num}.pdf'
    base_filename_png = f'confidence_vs_variance_round_{round_num}.png'
    
    if models_save:
        os.makedirs(models_save, exist_ok=True) 
        plot_filename = os.path.join(models_save, base_filename)
        base_filename_png = os.path.join(models_save, base_filename_png)
    else:
        plot_filename = base_filename

    plt.savefig(plot_filename,bbox_inches='tight')
    plt.savefig(base_filename_png,bbox_inches='tight')
    print(f"Successfully generated and saved full plot: {plot_filename}")
    plt.close()

def aggregate_logits_corrected(args, local_logits, num_classes, plot_analysis=False, round = round):
    
    global_plot_data = []
    aggregated_logits = {}
    
    client_id_map = {} 
    current_client_id = 0
    
    for i, logit_dict in enumerate(local_logits): 
        client_id = i
        
        for key, value in logit_dict.items():
            if key not in aggregated_logits:
                aggregated_logits[key] = []
            
            if isinstance(value, list):
                for val in value:
                    aggregated_logits[key].append({'logit': val, 'client_id': client_id})
            else:
                aggregated_logits[key].append({'logit': value, 'client_id': client_id})
    
    final_logits = []
    
    for key, values_list in aggregated_logits.items():
        
        logits_only = [
            v['logit'] if isinstance(v['logit'], torch.Tensor) else torch.tensor(v['logit'], dtype=torch.float32)
            for v in values_list
        ]
        
        current_client_ids = torch.tensor([v['client_id'] for v in values_list])

        values = torch.stack(logits_only).float()

        client_variances = torch.var(values, dim=1, unbiased=False)

        if plot_analysis:
            probabilities = torch.softmax(values, dim=1)
            confidence_scores, _ = torch.max(probabilities, dim=1)

            for conf, var, client_id in zip(confidence_scores.cpu().numpy(), client_variances.cpu().numpy(), current_client_ids.cpu().numpy()):
                global_plot_data.append((conf, var, client_id))

        total_var = torch.sum(client_variances)
        
        if total_var == 0:
            weights = torch.ones_like(client_variances) / len(client_variances)
        else:
            weights = client_variances / total_var

        weights_expanded = weights.unsqueeze(1)
        
        weighted_values = weights_expanded * values
        
        aggregated_logit = torch.sum(weighted_values, dim=0)

        final_logits.append(aggregated_logit)

    if plot_analysis:
        plot_full_scatter(global_plot_data, args.models_save, round)
    # ----------------------------------------
    
    class_counts = {i: 0 for i in range(num_classes)}
    for logits in final_logits:
        class_label = torch.argmax(logits).item()
        class_counts[class_label] += 1

    return final_logits

def aggregate_logits_save(args, local_logits, num_classes):
    
    aggregated_logits = {}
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

    class_counts = {i: 0 for i in range(num_classes)}
    for logits in final_logits:
        class_label = torch.argmax(logits).item()
        class_counts[class_label] += 1
    return final_logits

def calculate_weights_avg(filtered_data, beta=0.9):
    num_samples = len(filtered_data)
    indices = np.arange(num_samples)
    weights = beta ** indices[::-1]
    weights = weights / np.sum(weights)  # Normalize weights
    return weights


def filter_public_data(args, global_model, public_dataset, global_protos, global_logits, global_round = 0):

    public_loader = torch.utils.data.DataLoader(public_dataset, batch_size=args.global_bs, shuffle=False)
    filtered_data = []
    selected_distance = None

    # To keep track of original indices
    original_indices = list(range(len(public_dataset)))

    if global_round == 0:
        # If global model is not initialized, select all samples
        for idx, (images, labels) in enumerate(public_loader):
            filtered_data.extend(zip(images.cpu().numpy(), labels.cpu().numpy()))
        selected_logits = copy.deepcopy(global_logits)

        # Clear CUDA memory
        del images, labels, global_model, public_dataset, global_logits, public_loader
        torch.cuda.empty_cache()
        gc.collect()

    else:
        global_model.eval()
        with torch.no_grad():
            for batch_idx, (images, _) in enumerate(public_loader):
                images = images.to(args.device)
                start_idx = batch_idx * args.global_bs
                end_idx = min((batch_idx + 1) * args.global_bs, len(global_logits))
                if start_idx >= len(global_logits):
                    break

                batch_logits = [global_logits[i].cpu().numpy() for i in range(start_idx, end_idx)]
                batch_logits = np.array(batch_logits)
                
                normalized_logits = torch.tensor(batch_logits, dtype=torch.float32).cpu().numpy()

                _, server_proto_features = global_model(images)

                for i in range(len(batch_logits)):
                    yi = torch.argmax(torch.tensor(normalized_logits[i])).item()  # pseudo-label

                    if yi in global_protos:
                        prototype = None
                        # Extract prototype from the global prototypes for the sample
                        if isinstance(global_protos[yi], torch.Tensor):
                            prototype = global_protos[yi].clone().detach().to(args.device)
                        else:
                            prototype = global_protos[yi][0].clone().detach().to(args.device)

                        xi = server_proto_features[i].cpu().numpy()
                        distance = np.linalg.norm(xi - prototype.cpu().numpy()) 

                        filtered_data.append((original_indices[start_idx + i], distance, images[i].cpu().numpy(), yi))


        if len(filtered_data) > 0 and global_round > 0:
             plot_save_path = os.path.join(args.models_save, f"plot_1_distance_dist_round_{global_round}.png")
             plot_prototype_distance_distribution(filtered_data, plot_save_path)

        filtered_data.sort(key=lambda x: x[1])
        num_samples = 0
        
        if args.loss_adjust_and_kdhtfl and not args.sample_filter_ablation:
            num_samples = int(len(filtered_data))
        else:
            num_samples = int(len(filtered_data) * args.big0)

        selected_data = filtered_data[:num_samples]

        selected_indices = [x[0] for x in selected_data]
        selected_distance = [x[1] for x in selected_data]
        selected_images = np.array([x[2] for x in selected_data])
        selected_labels = np.array([x[3] for x in selected_data])

        filtered_data = list(zip(selected_images, selected_labels))

        selected_logits = [global_logits[idx] for idx in selected_indices]
        selected_logits = [torch.tensor(logit).cpu().numpy().tolist() if isinstance(logit, np.ndarray) else logit for logit in selected_logits]

        print(f'selected_logits: {len(selected_logits)}')

        # Clear CUDA memory
        del images, server_proto_features, batch_logits, normalized_logits, global_model, public_dataset, public_loader
        torch.cuda.empty_cache()
        gc.collect()

    return filtered_data, selected_logits, selected_distance

def global_logits_vs_public_label(public_batch_dataset, final_logits, num_classes):

    # Initialize a matrix to store the results
    confusion_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int32)

    # Compute the class label distribution from final_logits
    total_samples = len(public_batch_dataset)
    print(f'total_samples: {total_samples}')
    correct_predictions = 0

    for idx, (image, actual_label) in enumerate(public_batch_dataset):
        # Get the corresponding logits for the sample
        logits = final_logits[idx].clone().detach()

        # Apply softmax to get class probabilities
        probabilities = torch.softmax(logits, dim=0)

        # Compute predicted label
        predicted_label = torch.argmax(probabilities).item()
        actual_label = actual_label.item()

        # Update the confusion matrix
        confusion_matrix[actual_label, predicted_label] += 1

        # Count correct predictions
        if predicted_label == actual_label:
            correct_predictions += 1

    # Calculate accuracy
    accuracy = correct_predictions / total_samples

    # Print the confusion matrix
    print("\nConfusion Matrix (Actual \\ Predicted):")
    header = "{:<12}".format("Actual\\Pred ") + " ".join(["{:<6}".format(i) for i in range(num_classes)])
    print(header)
    print("-" * (14 + 6 * num_classes))
    for actual_label in range(num_classes):
        row = "{:<12}".format(actual_label) + " ".join(["{:<6}".format(confusion_matrix[actual_label, pred]) for pred in range(num_classes)])
        print(row)

    # Print accuracy
    print(f"Global Logits and public data accuracy: {accuracy * 100:.2f}% \n")


def train_global_model_weight_kdhtfl(args, global_logits, global_protos, public_subset, global_model, test_dataset, global_round):
    global_model.train()
    global_model.to(args.device)

    public_subset = IndexedDataset(public_subset)
    public_loader = torch.utils.data.DataLoader(public_subset, args.global_bs, shuffle=True)
    
    optimizer = optim.Adam(global_model.parameters(), lr=args.lr, weight_decay=5e-4)
    criterion_ce = nn.CrossEntropyLoss(reduction='none')  # No reduction to adjust individual sample losses
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    criterion_mse = nn.MSELoss()

    # Precompute adjustment factors for the entire dataset
    total_samples = len(public_subset)
    ranks = torch.arange(1, total_samples + 1).float()
    normalized_ranks = 1 - (ranks - 1) / (total_samples - 1)
    adjustment_factors = normalized_ranks * args.delta_max

    print("Global Model Training ... ")
    for epoch in range(args.global_epochs):
        epoch_loss = 0
        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            optimizer.zero_grad()

            if images.size(0) < 2:
                continue

            start_idx = batch_idx * args.global_bs
            if start_idx >= total_samples:
                break

            logits_output, proto_features = global_model(images)
            local_logits_temp = logits_output / args.temperature  # Scale local logits with temperature

            batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])
            batch_weights = adjustment_factors[indices].to(args.device)
            pseudo_labels = torch.argmax(batch_logits, dim=1)
    
            ce_loss = criterion_ce(local_logits_temp, pseudo_labels)

            # Adjust CE loss with the adjustment factors
            adjusted_ce_loss = ce_loss * (1 + batch_weights)
            weighted_ce_loss = adjusted_ce_loss.sum() / len(images)  # Sum the adjusted CE loss

            kl_loss = F.kl_div(
                F.log_softmax(local_logits_temp, dim=1),  # Apply log softmax to temperature-scaled local logits
                batch_logits,           # Apply softmax to temperature-scaled teacher logits (batch_logits)
                reduction='batchmean'
            )
            kl_loss *= (args.temperature ** 2)

            # Prototype loss
            proto_loss = 0
            l_reg = 0
            for i in range(proto_features.size(0)):
                label = pseudo_labels[i].item()
                if label in global_protos:
                    proto = global_protos[label][0].clone().detach().to(args.device)
                    if proto.shape != proto_features[i].shape:
                        proto = proto.expand_as(proto_features[i])
                    proto_loss += criterion_mse(proto_features[i], proto)

                    # Compute the regularization term
                    zero_tensor = torch.tensor(0, device=proto.device)
                    l_reg += torch.max(zero_tensor, args.margin - torch.norm(proto - proto_features[i]))

            proto_loss = proto_loss / proto_features.size(0) #averaging the prototype loss by the batch size
            l_reg = l_reg / proto_features.size(0)  # averaging the regularization term across the batch

            if args.is_apply_ce_adjust_weight:
                kd_loss = kl_loss + weighted_ce_loss
            else:
                kd_loss = kl_loss + ce_loss.mean()

            # Total loss
            loss = kd_loss * args.theta + (1 - args.theta) * proto_loss
            #loss = kd_loss * args.theta + (1 - args.theta) * proto_loss + args.lambda_reg * l_reg

            if args.only_logits_loss:
                kd_loss = kl_loss + ce_loss.mean()
                loss = kd_loss
            
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if epoch % 5 == 0:
            print(f'Epoch [{epoch+1}/{args.global_epochs}], Loss: {epoch_loss:.4f}')
    
    evaluate_global_model(args, global_model, test_dataset)

    # Extract logits for public_subset using the global_model after training
    global_model.eval()
    extracted_logits = []
    with torch.no_grad():
        # for images, _ in public_loader:
        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            logits_output, _ = global_model(images)
            softmax_output = F.softmax(logits_output, dim=1)  # Apply softmax to the tensor
            extracted_logits.extend(softmax_output.cpu().numpy())  # Convert to numpy and extend the list

    return global_model.state_dict(), optimizer, loss, extracted_logits

def train_global_model_FedEKD(args, max_of_min_gap, global_logits, global_protos, public_subset, global_model, test_dataset, global_round):
    global_model.train()
    global_model.to(args.device)

    public_subset = IndexedDataset(public_subset)
    public_loader = torch.utils.data.DataLoader(public_subset, args.global_bs, shuffle=True)
    
    optimizer = optim.Adam(global_model.parameters(), lr=args.lr, weight_decay=5e-4)
    criterion_ce = nn.CrossEntropyLoss(reduction='none')  # No reduction to adjust individual sample losses
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    criterion_mse = nn.MSELoss()

    # Precompute adjustment factors for the entire dataset
    total_samples = len(public_subset)
    ranks = torch.arange(1, total_samples + 1).float()
    normalized_ranks = 1 - (ranks - 1) / (total_samples - 1)
    adjustment_factors = normalized_ranks * args.delta_max

    print("Global Model Training ... ")
    print(f'max_of_min_gap: {max_of_min_gap}')
    for epoch in range(args.global_epochs):
        epoch_loss = 0
        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            optimizer.zero_grad()
            if images.size(0) < 2:
                continue
            start_idx = batch_idx * args.global_bs
            if start_idx >= total_samples:
                break

            logits_output, proto_features = global_model(images)
            local_logits_temp = logits_output / args.temperature
            
            batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])

            pseudo_labels = torch.argmax(batch_logits, dim=1)
            
            ce_loss = criterion_ce(local_logits_temp, pseudo_labels)

            # Adjust CE loss with the adjustment factors
            batch_weights = adjustment_factors[indices].to(args.device)
            adjusted_ce_loss = ce_loss * (1 + batch_weights)
            weighted_ce_loss = adjusted_ce_loss.sum() / len(images)  

            kl_loss = F.kl_div(
                F.log_softmax(local_logits_temp, dim=1),
                batch_logits,         
                reduction='batchmean'
            )
            kl_loss *= (args.temperature ** 2)

            # Prototype loss
            proto_mse_loss = 0.0
            l_reg_loss = torch.tensor(0.0, device=args.device)  # Initialize l_reg without referencing proto

            for i in range(proto_features.size(0)):
                label = pseudo_labels[i].item()
                if label in global_protos:
                    # Initialize proto based on the global_protos structure
                    if isinstance(global_protos[label], torch.Tensor):
                        proto = global_protos[label].clone().detach().to(args.device)
                    else:
                        proto = global_protos[label][0].clone().detach().to(args.device)
                    
                    proto_mse_loss += criterion_mse(proto_features[i], proto)

                    if args.adaptive_margin:
                        max_gap_value = max_of_min_gap.item()  # Get the numeric value of the tensor
                        margin_value = float(args.margin)  # Ensure the margin is treated as a numeric value
                        proto_norm = torch.norm(proto - proto_features[i]).item()  # Get the numeric value of the norm

                        reg_term_value = max(0.0, min(margin_value, max_gap_value) - proto_norm)


                        l_reg_loss = l_reg_loss + torch.tensor(reg_term_value, device=args.device)

                    else:
                        proto_norm = torch.norm(proto - proto_features[i]).item()
                        reg_term_value = max(0.0, margin_value - proto_norm)

                        l_reg_loss = l_reg_loss + torch.tensor(reg_term_value, device=args.device)

            l_reg_loss = l_reg_loss / proto_features.size(0)
            proto_mse_loss = proto_mse_loss / proto_features.size(0)

            if args.is_apply_ce_adjust_weight:
                kd_loss = kl_loss + weighted_ce_loss
            else:
                kd_loss = kl_loss + ce_loss.mean()

            loss = kd_loss * args.theta + (1 - args.theta) * proto_mse_loss
            
            if args.only_logits_loss:
                loss = kl_loss + ce_loss.mean()

            if args.adaptive_margin:
                loss = kd_loss * args.theta + (1 - args.theta) * proto_mse_loss + args.lambda_reg * l_reg_loss
            
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if epoch % 2 == 0:
            print(f'Epoch [{epoch+1}/{args.global_epochs}], Loss: {epoch_loss:.4f}')
    
    test_accuracy, test_loss = evaluate_global_model(args, global_model, test_dataset)

    global_model.eval()
    extracted_logits = []
    with torch.no_grad():
        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            logits_output, _ = global_model(images)  # raw
            logits_output = logits_output / args.temperature  # add temperature
            softmax_output = F.softmax(logits_output, dim=1)  # apply softmax
            extracted_logits.extend(softmax_output.cpu().numpy())

    return global_model.state_dict(), optimizer, loss, extracted_logits, test_accuracy

def adjustment_factors_calc(delta_max, total_samples):

    positive_fraction = 0.7  # Fraction of ranks that should have positive adjustments
    num_positive = int(total_samples * positive_fraction)

    # Create adjustment factors with the first num_positive values as positive
    adjustment_factors = torch.zeros(total_samples)

    # Positive adjustment factors
    positive_ranks = torch.arange(1, num_positive + 1).float()
    normalized_positive_ranks = 1 - (positive_ranks - 1) / (num_positive - 1)
    adjustment_factors[:num_positive] = normalized_positive_ranks * delta_max

    # Negative adjustment factors
    num_negative = total_samples - num_positive
    if num_negative > 0:
        negative_ranks = torch.arange(1, num_negative + 1).float()
        normalized_negative_ranks = (negative_ranks - 1) / (num_negative - 1)
        adjustment_factors[num_positive:] = -normalized_negative_ranks * delta_max
    
    return adjustment_factors

def train_global_model_FedEKD_CE_loss(args, global_model, max_of_min_gap, global_logits, global_protos, public_subset, adjustment_factors):

    global_model.train()
    global_model.to(args.device)

    public_subset = IndexedDataset(public_subset)
    public_loader = torch.utils.data.DataLoader(public_subset, args.global_bs, shuffle=True)
    
    params  = get_lr_and_weight_decay(args.global_model_name, args.dataset)
    optimizer = optim.Adam(global_model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

    criterion_ce = nn.CrossEntropyLoss(reduction='none') 
    criterion_mse = nn.MSELoss()

    total_samples = len(public_subset)
    
    epoch_losses_ce = []
    epoch_losses_adjusted_ce = []
    epoch_losses_kl = []
    epoch_losses_kd = []
    epoch_losses_proto_mse = []
    epoch_losses_total = []

    print("Global Model Training ... ")
    print(f'max_of_min_gap: {max_of_min_gap}')
    for epoch in range(args.global_epochs):
        epoch_loss = 0
        epoch_ce_loss = 0
        epoch_adjusted_ce_loss = 0
        epoch_kl_loss = 0
        epoch_kd_loss = 0
        epoch_proto_mse_loss = 0
        epoch_total_loss = 0

        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            
            if images.size(0) < 2:
                continue
            start_idx = batch_idx * args.global_bs
            if start_idx >= total_samples:
                break

            logits_output, proto_features = global_model(images)
            local_logits_temp = logits_output / args.temperature
            
            batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])
            pseudo_labels = torch.argmax(batch_logits, dim=1)
            ce_loss = criterion_ce(local_logits_temp, pseudo_labels)

            optimizer.zero_grad()   

            adjusted_ce_loss = torch.tensor(0.0, device=args.device)

            if args.curr_g_round > 0: 
                batch_weights = adjustment_factors[indices].to(args.device) 
                adjusted_ce_loss = ce_loss * batch_weights  
                adjusted_ce_loss = adjusted_ce_loss.mean()
                ce_loss = ce_loss.mean()
            else:
                ce_loss = ce_loss.mean()

            kl_loss = F.kl_div(
                F.log_softmax(local_logits_temp, dim=1),
                batch_logits,         
                reduction='batchmean'
            )
            kl_loss *= (args.temperature ** 2)

            proto_mse_loss = 0.0

            for i in range(proto_features.size(0)):
                label = pseudo_labels[i].item()
                if label in global_protos:
                    if isinstance(global_protos[label], torch.Tensor):
                        proto = global_protos[label].clone().detach().to(args.device)
                    else:
                        proto = global_protos[label][0].clone().detach().to(args.device)
                    proto_mse_loss += criterion_mse(proto_features[i], proto)

            proto_mse_loss = proto_mse_loss / proto_features.size(0)
            
            # if args.sample_filter_ablation is 1: then no weight apply to the samples
            if args.curr_g_round > 0 and not args.sample_filter_ablation:
                kd_loss = kl_loss + adjusted_ce_loss
            else:
                kd_loss = kl_loss + ce_loss

            if args.FedTGP:
                kd_loss = kl_loss + ce_loss

            loss = kd_loss * args.theta + (1 - args.theta) * proto_mse_loss
            
            loss.backward()
            optimizer.step()

            # Accumulate epoch-wise losses
            epoch_ce_loss += ce_loss.item()
            epoch_adjusted_ce_loss += adjusted_ce_loss.item()
            epoch_kl_loss += kl_loss.item()
            epoch_kd_loss += kd_loss.item() * args.theta 
            epoch_proto_mse_loss += proto_mse_loss.item() * (1 - args.theta)
            epoch_total_loss += loss.item()

        epoch_losses_ce.append(epoch_ce_loss)
        epoch_losses_adjusted_ce.append(epoch_adjusted_ce_loss)
        epoch_losses_kl.append(epoch_kl_loss)
        epoch_losses_kd.append(epoch_kd_loss)
        epoch_losses_proto_mse.append(epoch_proto_mse_loss)
        epoch_losses_total.append(epoch_total_loss)
        
        # print(f'Epoch [{epoch+1}/{args.global_epochs}]')
        # print(f'CE Loss: {epoch_ce_loss:.4f}, Adjusted CE Loss: {epoch_adjusted_ce_loss:.4f}, '
        #     f'KL Loss: {epoch_kl_loss:.4f}, KD Loss: {epoch_kd_loss:.4f}, Proto MSE Loss: {epoch_proto_mse_loss:.4f}, '
        #     f'Total Loss: {epoch_total_loss:.4f}')
    
    print("Epoch Losses (CE):", epoch_losses_ce)
    print("Epoch Losses (Adjusted CE):", epoch_losses_adjusted_ce)
    print("Epoch Losses (KL):", epoch_losses_kl)
    print("Epoch Losses (KD):", epoch_losses_kd)
    print("Epoch Losses (Proto MSE):", epoch_losses_proto_mse)
    print("Epoch Losses (Total):", epoch_losses_total)
    
    test_dataset = load_test_dataset(args.client_dataset_save_path)
    test_accuracy, avg_test_loss = evaluate_global_model(args, global_model, test_dataset)

    # Extract logits for public_subset using the global_model after training
    global_model.eval()
    extracted_logits = []
    images, labels = None, None
    with torch.no_grad():
        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            logits_output, _ = global_model(images)  # raw
            logits_output = logits_output / args.temperature  # add temperature
            softmax_output = F.softmax(logits_output, dim=1)  # apply softmax
            extracted_logits.extend(softmax_output.cpu().numpy())

    save_item(global_model, 'server', f'model', args.models_save)

    # Clear CUDA memory
    del logits_output, proto_features, images, batch_logits, test_dataset
    torch.cuda.empty_cache()
    gc.collect()

    return extracted_logits, test_accuracy, avg_test_loss
