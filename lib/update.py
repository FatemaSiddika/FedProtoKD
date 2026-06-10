#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import copy
import numpy as np
from lib.models.models import CNNFemnist
import torch.nn.functional as F
from collections import Counter
from FLServer import evaluate_global_model
from lib.utils import load_test_dataset,agg_func_FedProto, load_item, save_item, load_individual_client_dataset, load_local_model_name_dim, load_class_list_pkl_file, get_lr_and_weight_decay, load_model_rank_mapping
import gc

import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from lib.models.models import AttentionProtoAligner


def save_protos(args, alg):
    """ Returns the test accuracy and loss.
    """
    loss, total, correct = 0.0, 0.0, 0.0

    device = args.device
    criterion = nn.NLLLoss().to(device)

    agg_protos_label = {}
    for idx in range(args.num_users):
        agg_protos_label[idx] = {}
        model = load_item("client", f'model_{idx}', args.models_save)
        model.to(args.device)
        test_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "test")
        testloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.local_bs, shuffle=True)

        model.eval()
        for batch_idx, (images, labels) in enumerate(testloader):
            images, labels = images.to(device), labels.to(device)

            model.zero_grad()
            outputs, protos = model(images)

            batch_loss = criterion(outputs, labels)
            loss += batch_loss.item()

            # prediction
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

            for i in range(len(labels)):
                if labels[i].item() in agg_protos_label[idx]:
                    agg_protos_label[idx][labels[i].item()].append(protos[i, :])
                else:
                    agg_protos_label[idx][labels[i].item()] = [protos[i, :]]

    x = []
    y = []
    d = []
    for i in range(args.num_users):
        for label in agg_protos_label[i].keys():
            for proto in agg_protos_label[i][label]:
                # Ensure proto is on CPU before converting to NumPy
                tmp = proto.cpu().detach().numpy()  # Move to CPU first
                x.append(tmp)
                y.append(label)
                d.append(i)

    x = np.array(x)
    y = np.array(y)
    d = np.array(d)
    np.save(f'{args.models_save}/' + alg + '_protos.npy', x)
    np.save(f'{args.models_save}/' + alg + '_labels.npy', y)
    np.save(f'{args.models_save}/' + alg + '_idx.npy', d)

    print("Save protos and labels successfully.")   


class LocalUpdate(object):
    def __init__(self, args):
        self.args = args
        self.train_dataset =  None,
        self.test_dataset =  None,
        self.criterion = nn.NLLLoss()

    def update_weights_prox(self, idx, local_weights, model, global_round):
        model.train()
        epoch_loss = []
        if idx in local_weights.keys():
            w_old = local_weights[idx]
        w_avg = model.state_dict()
        loss_mse = nn.MSELoss().to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr, weight_decay=1e-4)

        for iter in range(self.args.local_train_ep):
            batch_loss = []
            for batch_idx, (images, labels_g) in enumerate(self.trainloader):
                images, labels = images.to(self.device), labels_g.to(self.device)
                model.zero_grad()
                log_probs, protos = model(images)
                loss = self.criterion(log_probs, labels)
                if idx in local_weights.keys():
                    loss2 = 0
                    for para in w_avg.keys():
                        loss2 += loss_mse(w_avg[para].float(), w_old[para].float())
                    loss2 /= len(local_weights)
                    loss += loss2 * 150
                loss.backward()
                optimizer.step()
                _, y_hat = log_probs.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()
                if self.args.verbose and (batch_idx % 200 == 0) and (iter % 10 ==0):
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(global_round, idx, iter, batch_idx * len(images), len(self.trainloader.dataset), 100. * batch_idx / len(self.trainloader), loss.item(), acc_val.item()))
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        return model.state_dict(), sum(epoch_loss) / len(epoch_loss), acc_val.item()


    def train_local_model_FedEKD(self, args, idx, max_of_min_gap, global_protos, model_name, public_dataset):
        
        params = get_lr_and_weight_decay(model_name, args.dataset)
        public_loader = torch.utils.data.DataLoader(public_dataset, batch_size=args.local_bs, shuffle=False)

        if args.curr_g_round > 0:
            model_name, model_feature_dim = load_local_model_name_dim(args.models_save, idx)
            proto_aligner = AttentionProtoAligner(input_dims=args.proto_comn_dim, target_dim=model_feature_dim).to(args.device)
            aligned_global_protos = copy.deepcopy(global_protos)
            
            if args.proto_comn_dim != model_feature_dim and not args.local_learnable_layer:
                #print(f'idx: {idx} feature_dim: {feature_dim} global dim: {args.proto_comn_dim}')
                for label in range(args.num_classes):
                    if label in aligned_global_protos:
                        proto = aligned_global_protos[label]
                        if isinstance(proto, list): 
                            proto = proto[0]
                    
                        #print(f"Before alignment - Label {label}: {proto.shape}")
                        aligned_proto = proto_aligner(proto.clone().detach().to(args.device))

                        #print(f"After alignment - Label {label}: {aligned_proto.shape}")
                        aligned_global_protos[label] = aligned_proto
        else:
            aligned_global_protos = copy.deepcopy(global_protos)

        model = load_item("client", f'model_{idx}', args.models_save)

        criterion_ce = nn.CrossEntropyLoss()
        
        train_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "train")
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.local_bs, shuffle=True)
    
        test_dataset = load_individual_client_dataset(self.args.client_dataset_save_path, idx, "test")
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.args.local_bs, shuffle=True)
        # print(f'idx: {idx} test_loader: {len(test_loader)}')

        model.train()
        epoch_loss = {'total': [], '1': [], '2': []}
        local_logits = {}
        criterion_ce = nn.CrossEntropyLoss()
        criterion_mse = nn.MSELoss()
        print(f"idx: {idx} lr: {params['learning_rate']} wd: {params['weight_decay']}")

        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

        for iter in range(args.local_train_ep):
            batch_loss = {'total': [], '1': [], '2': []}
            agg_protos_label = {}
            epoch_loss_ce = 0
            local_prototypes = None
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                if images.size(0) < 2: 
                    continue

                local_logits, local_prototypes = model(images)
                loss_ce = criterion_ce(local_logits, labels)
                loss_mse = 0
                loss = None
  
                if args.curr_g_round > 0:
                    loss_mse = 0.0  

                    for i in range(len(labels)):
                        label = labels[i].item()
                        if label in aligned_global_protos:
                            if isinstance(aligned_global_protos[label], torch.Tensor):
                                proto = aligned_global_protos[label].clone().detach().to(args.device)
                            else:
                                proto = aligned_global_protos[label][0].clone().detach().to(args.device)

                            loss_mse += criterion_mse(local_prototypes[i], proto)

                    loss_mse = torch.tensor(loss_mse / local_prototypes.size(0), device=args.device)  
                    loss = loss_ce + args.epsilon * loss_mse
                    
                else:
                    loss = loss_ce

                model.zero_grad()
                
                loss.backward()
                optimizer.step()

                epoch_loss_ce += loss

                if iter == (args.local_train_ep - 1):
                    for i in range(len(labels)):
                        if labels[i].item() in agg_protos_label:
                            agg_protos_label[labels[i].item()].append(local_prototypes[i,:].detach().clone())
                        else:
                            agg_protos_label[labels[i].item()] = [local_prototypes[i,:].detach().clone()]

                    adjusted_protos_label = {}

                    for label in agg_protos_label:
                        adjusted_protos_label = agg_protos_label

                local_logits = local_logits[:, 0:args.num_classes]
                _, y_hat = local_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if self.args.verbose and (batch_idx % 200 == 0) and (iter % 5 == 0):
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        args.curr_g_round+1, idx, iter, batch_idx * len(images), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item(), acc_val.item()))
                batch_loss['total'].append(loss.item())
                batch_loss['1'].append(loss_ce.item())
                if args.curr_g_round > 0:
                    batch_loss['2'].append(loss_mse.item())
            
            del labels, images, local_prototypes
            torch.cuda.empty_cache() 
            gc.collect()

            epoch_loss['total'].append(sum(batch_loss['total']) / len(batch_loss['total']))
            epoch_loss['1'].append(sum(batch_loss['1']) / len(batch_loss['1']))
            if args.curr_g_round > 0:
                epoch_loss['2'].append(sum(batch_loss['2']) / len(batch_loss['2']))

        epoch_loss['total'] = sum(epoch_loss['total']) / len(epoch_loss['total'])
        epoch_loss['1'] = sum(epoch_loss['1']) / len(epoch_loss['1'])
        if args.curr_g_round > 0:
            epoch_loss['2'] = sum(epoch_loss['2']) / len(epoch_loss['2'])

        model.eval()
        correct = 0
        total = 0
        test_loss = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(args.device), labels.to(args.device)
                logits_outputs, _ = model(images)
                loss = criterion_ce(logits_outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(logits_outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            del labels, images
            torch.cuda.empty_cache()
            gc.collect()

        test_accuracy = 100 * correct / total
        test_avg_loss = test_loss / len(test_loader)

        print(f'| Global Round : {args.curr_g_round+1} | User: {idx} | Test Loss: {test_avg_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%')

        # Step 3: Infer on public dataset to get logits
        model.eval()
        local_logits = {}
        total_samples = 0
        correct_predictions = 0
        class_distribution = Counter()
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(public_loader):
                class_distribution.update(labels.cpu().numpy())
                images, labels = images.to(args.device), labels.to(args.device)
                logits, _ = model(images)
                logits = logits / args.temperature
                softmax_prob = F.softmax(logits, dim=1)
                _, predicted_classes = torch.max(softmax_prob, dim=1)
                correct_predictions += (predicted_classes == labels).sum().item()
                total_samples += labels.size(0)
                for i in range(softmax_prob.size(0)):
                    sample_index = batch_idx * self.args.local_bs + i
                    if sample_index in local_logits:
                        local_logits[sample_index].append(softmax_prob[i, :].detach().cpu().numpy())
                    else:
                        local_logits[sample_index] = [softmax_prob[i, :].detach().cpu().numpy()]
    

            del labels, images, batch_idx, softmax_prob, logits
            torch.cuda.empty_cache()
            gc.collect()

        accuracy = correct_predictions / total_samples
        print(f'Overall accuracy of clients model on public subset data: {accuracy * 100:.2f}%')
        
        save_item(model, "client", f'model_{idx}', args.models_save)  

        del model, optimizer, train_loader, train_dataset, public_loader, test_dataset, test_loader
        torch.cuda.empty_cache()
        gc.collect()

        return test_avg_loss, test_accuracy, adjusted_protos_label, local_logits
    
    
    def train_local_model_FedTGP(self, args, idx, global_protos, model_name):
        
        params = get_lr_and_weight_decay(model_name, args.dataset)

        if args.curr_g_round > 0:
            model_name, model_feature_dim = load_local_model_name_dim(args.models_save, idx)
            proto_aligner = AttentionProtoAligner(input_dims=args.proto_comn_dim, target_dim=model_feature_dim).to(args.device)
            aligned_global_protos = copy.deepcopy(global_protos)
            
            if args.proto_comn_dim != model_feature_dim and not args.local_learnable_layer:
                for label in range(args.num_classes):
                    if label in aligned_global_protos:
                        proto = aligned_global_protos[label]
                        if isinstance(proto, list): 
                            proto = proto[0]
                        aligned_proto = proto_aligner(proto.clone().detach().to(args.device))
                        aligned_global_protos[label] = aligned_proto
        else:
            aligned_global_protos = copy.deepcopy(global_protos)

        model = load_item("client", f'model_{idx}', args.models_save)

        criterion_ce = nn.CrossEntropyLoss()
        
        train_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "train")
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.local_bs, shuffle=True)
    
        test_dataset = load_individual_client_dataset(self.args.client_dataset_save_path, idx, "test")
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.args.local_bs, shuffle=True)
        # print(f'idx: {idx} test_loader: {len(test_loader)}')

        model.train()
        epoch_loss = {'total': [], '1': [], '2': []}
        local_logits = {}
        criterion_ce = nn.CrossEntropyLoss()
        criterion_mse = nn.MSELoss()
        print(f"idx: {idx} lr: {params['learning_rate']} wd: {params['weight_decay']}")

        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

        for iter in range(args.local_train_ep):
            batch_loss = {'total': [], '1': [], '2': []}
            agg_protos_label = {}
            epoch_loss_ce = 0
            local_prototypes = None
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                if images.size(0) < 2: 
                    continue

                local_logits, local_prototypes = model(images)
                loss_ce = criterion_ce(local_logits, labels)
                loss_mse = 0
                loss = None
  
                if args.curr_g_round > 0:
                    loss_mse = 0.0  

                    for i in range(len(labels)):
                        label = labels[i].item()
                        if label in aligned_global_protos:
                            if isinstance(aligned_global_protos[label], torch.Tensor):
                                proto = aligned_global_protos[label].clone().detach().to(args.device)
                            else:
                                proto = aligned_global_protos[label][0].clone().detach().to(args.device)

                            loss_mse += criterion_mse(local_prototypes[i], proto)

                    loss_mse = torch.tensor(loss_mse / local_prototypes.size(0), device=args.device)  
                    loss = loss_ce + args.epsilon * loss_mse
                    
                else:
                    loss = loss_ce

                model.zero_grad()
                
                loss.backward()
                optimizer.step()

                epoch_loss_ce += loss

                if iter == (args.local_train_ep - 1):
                    for i in range(len(labels)):
                        if labels[i].item() in agg_protos_label:
                            agg_protos_label[labels[i].item()].append(local_prototypes[i,:].detach().clone())
                        else:
                            agg_protos_label[labels[i].item()] = [local_prototypes[i,:].detach().clone()]

                    adjusted_protos_label = {}

                    for label in agg_protos_label:
                        adjusted_protos_label = agg_protos_label

                local_logits = local_logits[:, 0:args.num_classes]
                _, y_hat = local_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if self.args.verbose and (batch_idx % 200 == 0) and (iter % 5 == 0):
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        args.curr_g_round+1, idx, iter, batch_idx * len(images), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item(), acc_val.item()))
                batch_loss['total'].append(loss.item())
                batch_loss['1'].append(loss_ce.item())
                if args.curr_g_round > 0:
                    batch_loss['2'].append(loss_mse.item())
            
            del labels, images, local_prototypes
            torch.cuda.empty_cache() 
            gc.collect()

            epoch_loss['total'].append(sum(batch_loss['total']) / len(batch_loss['total']))
            epoch_loss['1'].append(sum(batch_loss['1']) / len(batch_loss['1']))
            if args.curr_g_round > 0:
                epoch_loss['2'].append(sum(batch_loss['2']) / len(batch_loss['2']))

        epoch_loss['total'] = sum(epoch_loss['total']) / len(epoch_loss['total'])
        epoch_loss['1'] = sum(epoch_loss['1']) / len(epoch_loss['1'])
        if args.curr_g_round > 0:
            epoch_loss['2'] = sum(epoch_loss['2']) / len(epoch_loss['2'])


        model.eval()
        correct = 0
        total = 0
        test_loss = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(args.device), labels.to(args.device)
                logits_outputs, _ = model(images)
                loss = criterion_ce(logits_outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(logits_outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            del labels, images
            torch.cuda.empty_cache()
            gc.collect()

        test_accuracy = 100 * correct / total
        test_avg_loss = test_loss / len(test_loader)

        print(f'| Global Round : {args.curr_g_round+1} | User: {idx} | Test Loss: {test_avg_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%')

        save_item(model, "client", f'model_{idx}', args.models_save)  

        del model, optimizer, train_loader, train_dataset, test_dataset, test_loader
        torch.cuda.empty_cache()
        gc.collect()

        return test_avg_loss, test_accuracy, adjusted_protos_label, local_logits
    
    def update_local_model(self, args, idx, global_logits, model_name, public_subset):

            model = load_item("client", f'model_{idx }', args.models_save)
            public_loader = torch.utils.data.DataLoader(IndexedDataset(public_subset), args.global_bs, shuffle=True)

            model.train()
            epoch_loss = {}
            local_logits = {}

            model = load_item("client", f'model_{idx}', args.models_save)
            params = get_lr_and_weight_decay(model_name, args.dataset)
            optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
            loss = None

            criterion_ce = nn.CrossEntropyLoss()
            criterion_kl = nn.KLDivLoss(reduction='batchmean')

            global_logits = np.array(global_logits) 
            global_logits = torch.tensor(global_logits, dtype=torch.float32) 

            for iter in range(self.args.local_trn_g_data):
                batch_loss = {}
                for batch_idx, (images, labels, indices) in enumerate(public_loader):
                    images = images.to(args.device)

                    model.zero_grad()
                    local_logits, features = model(images)

                    start_idx = batch_idx * args.local_bs

                    batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])

                    if start_idx >= len(global_logits):
                        break

                    if batch_logits.size(0) != local_logits.size(0):
                        batch_logits = batch_logits[:local_logits.size(0)]

                    # Calculate the cross-entropy loss
                    pseudo_labels = torch.argmax(batch_logits, dim=1)

                    local_logits_temp = local_logits / args.temperature
                    ce_loss = criterion_ce(local_logits, pseudo_labels)

                    kl_loss = F.kl_div(
                        F.log_softmax(local_logits_temp, dim=1),
                        batch_logits,          
                        reduction='batchmean'
                    )
                    # Multiply by temperature squared to compensate for the softened outputs
                    kl_loss *= (args.temperature ** 2)

                    # Total knowledge distillation loss
                    # equation 15
                    loss = args.gamma * kl_loss + (1 - args.gamma) * ce_loss

                    loss.backward()
                    optimizer.step()

                    if 'loss' not in batch_loss:
                        batch_loss['loss'] = []
                    batch_loss['loss'].append(loss.item())

                    if 'kl_loss' not in batch_loss:
                        batch_loss['kl_loss'] = []
                    batch_loss['kl_loss'].append(kl_loss.item())

                    if 'ce_loss' not in batch_loss:
                        batch_loss['ce_loss'] = []
                    batch_loss['ce_loss'].append(ce_loss.item())
                epoch_loss[iter] = sum([sum(losses) for losses in batch_loss.values()]) / len(batch_loss) if len(batch_loss) > 0 else 0
            acc_val = torch.eq(torch.argmax(local_logits, dim=1), torch.argmax(batch_logits, dim=1)).float().mean().item()
            
            test_dataset = load_individual_client_dataset(self.args.client_dataset_save_path, idx, "test")
            _, _ = evaluate_clients_model(args, model, test_dataset)

            save_item(model, "client", f'model_{idx}', args.models_save)  
            del model, optimizer, public_loader, public_subset, test_dataset
            torch.cuda.empty_cache()
            gc.collect()

    def update_local_model_FedProtoKD(self, args, idx, global_logits, model_name, public_subset, adjustment_factors):

            model = load_item("client", f'model_{idx }', args.models_save)
            public_loader = torch.utils.data.DataLoader(IndexedDataset(public_subset), args.global_bs, shuffle=True)

            model.train()
            epoch_loss = {}
            local_logits = {}

            model = load_item("client", f'model_{idx}', args.models_save)
            params = get_lr_and_weight_decay(model_name, args.dataset)
            optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
            loss = None

            criterion_ce = nn.CrossEntropyLoss(reduction='none') 

            global_logits = np.array(global_logits) 
            global_logits = torch.tensor(global_logits, dtype=torch.float32) 

            for iter in range(self.args.local_trn_g_data):
                batch_loss = {}
                for batch_idx, (images, labels, indices) in enumerate(public_loader):
                    images = images.to(args.device)

                    model.zero_grad()
                    local_logits, features = model(images)

                    start_idx = batch_idx * args.local_bs

                    batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])

                    if start_idx >= len(global_logits):
                        break

                    if batch_logits.size(0) != local_logits.size(0):
                        batch_logits = batch_logits[:local_logits.size(0)]

                    # Calculate the cross-entropy loss
                    pseudo_labels = torch.argmax(batch_logits, dim=1)

                    local_logits_temp = local_logits / args.temperature
                    ce_loss = criterion_ce(local_logits, pseudo_labels)


                    adjusted_ce_loss = torch.tensor(0.0, device=args.device)
                    if args.curr_g_round > 0: 
                        batch_weights = adjustment_factors[indices].to(args.device) 
                        adjusted_ce_loss = ce_loss * batch_weights  
                        ce_loss = adjusted_ce_loss.mean()
                    else:
                        ce_loss = ce_loss.mean()

                    kl_loss = F.kl_div(
                        F.log_softmax(local_logits_temp, dim=1),
                        batch_logits,          
                        reduction='batchmean'
                    )
                    # Multiply by temperature squared to compensate for the softened outputs
                    kl_loss *= (args.temperature ** 2)

                    # Total knowledge distillation loss
                    # equation 15
                    loss = args.gamma * kl_loss + (1 - args.gamma) * ce_loss

                    loss.backward()
                    optimizer.step()

                    if 'loss' not in batch_loss:
                        batch_loss['loss'] = []
                    batch_loss['loss'].append(loss.item())

                    if 'kl_loss' not in batch_loss:
                        batch_loss['kl_loss'] = []
                    batch_loss['kl_loss'].append(kl_loss.item())

                    if 'ce_loss' not in batch_loss:
                        batch_loss['ce_loss'] = []
                    batch_loss['ce_loss'].append(ce_loss.item())
                epoch_loss[iter] = sum([sum(losses) for losses in batch_loss.values()]) / len(batch_loss) if len(batch_loss) > 0 else 0
            acc_val = torch.eq(torch.argmax(local_logits, dim=1), torch.argmax(batch_logits, dim=1)).float().mean().item()
            
            test_dataset = load_individual_client_dataset(self.args.client_dataset_save_path, idx, "test")
            _, _ = evaluate_clients_model(args, model, test_dataset)

            save_item(model, "client", f'model_{idx}', args.models_save)  
            del model, optimizer, public_loader, public_subset, test_dataset
            torch.cuda.empty_cache()
            gc.collect()

    def train_local_model_FedProx(self, args, idx, model_name, fedAvgModel):

        params = get_lr_and_weight_decay(model_name, args.dataset)
        model = load_item("client", f'model_{idx}', args.models_save)
        
        train_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "train")
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.local_bs, shuffle=True)
        num_data_points = len(train_dataset)
        epoch_loss = {'total': [], '1': [], '2': []}

        model.train()
        epoch_loss = []
        
        w_old = model.state_dict()  
        if args.curr_g_round > 0:
            w_avg = fedAvgModel
        else:
            w_avg = None

        loss_mse = nn.MSELoss().to(args.device)
        criterion_ce = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

        for iter in range(args.local_train_ep):
            batch_loss = []
            for batch_idx, (images, labels_g) in enumerate(train_loader):
                images, labels = images.to(args.device), labels_g.to(args.device)

                if images.size(0) < 2: 
                    continue

                model.zero_grad()
                raw_logits, protos = model(images)
                loss = criterion_ce(raw_logits, labels)

                if w_avg is not None:
                    loss2 = 0
                    for para in w_avg.keys():
                        loss2 += loss_mse(w_avg[para].float(), w_old[para].float())  
                    loss2 /= len(w_avg)
                    loss += loss2 * args.proximal_regularization  

                loss.backward()
                optimizer.step()

                _, y_hat = raw_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if args.verbose and (batch_idx % 200 == 0) and iter % 2 ==0 :
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        args.curr_g_round, idx, iter, batch_idx * len(images),
                        len(train_dataset),
                        100. * batch_idx / len(train_loader),
                        loss.item(),
                        acc_val.item()))
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))

        test_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "test")
        test_accuracy, tst_avg_loss = evaluate_clients_model(args, model, test_dataset)

        save_item(model, "client", f'model_{idx}', args.models_save)  

        del model, optimizer, test_dataset, train_dataset, train_loader
        torch.cuda.empty_cache()
        gc.collect()  

        return sum(epoch_loss) / len(epoch_loss), acc_val.item(), test_accuracy, tst_avg_loss, num_data_points

    def train_local_model_FedProx_gradients(self, args, idx, model_name, fedAvgModel):
        params = get_lr_and_weight_decay(model_name, args.dataset)
        model = load_item("client", f'model_{idx}', args.models_save)
        
        train_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "train")
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.local_bs, shuffle=True)
        num_data_points = len(train_dataset)
        epoch_loss = []

        model.train()
        w_old = model.state_dict()
        if args.curr_g_round > 0:
            w_avg = fedAvgModel
        else:
            w_avg = None

        loss_mse = nn.MSELoss().to(args.device)
        criterion_ce = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

        gradients = {name: torch.zeros_like(param) for name, param in model.named_parameters()}

        for iter in range(args.local_train_ep):
            batch_loss = []
            for batch_idx, (images, labels_g) in enumerate(train_loader):
                images, labels = images.to(args.device), labels_g.to(args.device)

                if images.size(0) < 2: 
                    continue

                model.zero_grad()
                raw_logits, protos = model(images)
                loss = criterion_ce(raw_logits, labels)

                if w_avg is not None:
                    loss2 = 0
                    # Iterate over parameters to calculate FedProx loss
                    for name, param in w_avg.named_parameters():
                        if name in w_old:
                            loss2 += loss_mse(param.float(), w_old[name].float())
                    loss2 /= len(w_avg.state_dict())
                    loss += loss2 * args.proximal_regularization  

                loss.backward()

                for name, param in model.named_parameters():
                    if param.grad is not None:
                        gradients[name] += param.grad.data.clone()

                optimizer.step()

                _, y_hat = raw_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if args.verbose and (batch_idx % 500 == 0) and iter % 2 == 0:
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        args.curr_g_round, idx, iter, batch_idx * len(images),
                        len(train_dataset),
                        100. * batch_idx / len(train_loader),
                        loss.item(),
                        acc_val.item()))
                batch_loss.append(loss.item())

            epoch_loss.append(sum(batch_loss) / len(batch_loss))

        for name in gradients:
            gradients[name] /= num_data_points

        test_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "test")
        test_accuracy, tst_avg_loss = evaluate_clients_model(args, model, test_dataset)

        save_item(model, "client", f'model_{idx}', args.models_save)
        del model, optimizer, test_dataset, train_dataset, train_loader
        torch.cuda.empty_cache()
        gc.collect()

        return sum(epoch_loss) / len(epoch_loss), acc_val.item(), test_accuracy, tst_avg_loss, num_data_points, gradients

    def train_local_model_FedProto(self, args, idx, global_protos, model_name):
        params = get_lr_and_weight_decay(model_name, args.dataset)

        if args.curr_g_round > 0:
            model_name, model_feature_dim = load_local_model_name_dim(args.models_save, idx)
            proto_aligner = AttentionProtoAligner(input_dims=args.proto_comn_dim, target_dim=model_feature_dim).to(args.device)
            aligned_global_protos = copy.deepcopy(global_protos)
            
            if args.proto_comn_dim != model_feature_dim and not args.local_learnable_layer:
                for label in range(args.num_classes):
                    if label in aligned_global_protos:
                        proto = aligned_global_protos[label]
                        if isinstance(proto, list): 
                            proto = proto[0]
                        aligned_proto = proto_aligner(proto.clone().detach().to(args.device))
                        aligned_global_protos[label] = aligned_proto
        else:
            aligned_global_protos = copy.deepcopy(global_protos)

        model = load_item("client", f'model_{idx}', args.models_save)

        criterion_ce = nn.CrossEntropyLoss()
        
        train_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "train")
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.local_bs, shuffle=True)
    
        test_dataset = load_individual_client_dataset(self.args.client_dataset_save_path, idx, "test")
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.args.local_bs, shuffle=True)
        # print(f'idx: {idx} test_loader: {len(test_loader)}')

        model.train()
        epoch_loss = {'total': [], '1': [], '2': []}
        local_logits = {}
        criterion_ce = nn.CrossEntropyLoss()
        criterion_mse = nn.MSELoss()
        print(f"idx: {idx} lr: {params['learning_rate']} wd: {params['weight_decay']}")

        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

        for iter in range(args.local_train_ep):
            batch_loss = {'total': [], '1': [], '2': []}
            agg_protos_label = {}
            epoch_loss_ce = 0
            local_prototypes = None
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                if images.size(0) < 2: 
                    continue

                local_logits, local_prototypes = model(images)
                loss_ce = criterion_ce(local_logits, labels)
                loss_mse = 0
                loss = None
  
                if args.curr_g_round > 0:
                    loss_mse = 0.0  

                    for i in range(len(labels)):
                        label = labels[i].item()
                        if label in aligned_global_protos:
                            if isinstance(aligned_global_protos[label], torch.Tensor):
                                proto = aligned_global_protos[label].clone().detach().to(args.device)
                            else:
                                proto = aligned_global_protos[label][0].clone().detach().to(args.device)

                            loss_mse += criterion_mse(local_prototypes[i], proto)

                    loss_mse = torch.tensor(loss_mse / local_prototypes.size(0), device=args.device)  
                    loss = loss_ce + args.epsilon * loss_mse
                    
                else:
                    loss = loss_ce

                model.zero_grad()
                
                # loss.backward(retain_graph=True)
                loss.backward()
                optimizer.step()

                epoch_loss_ce += loss

                if iter == (args.local_train_ep - 1):
                    for i in range(len(labels)):
                        if labels[i].item() in agg_protos_label:
                            agg_protos_label[labels[i].item()].append(local_prototypes[i,:].detach().clone())
                        else:
                            agg_protos_label[labels[i].item()] = [local_prototypes[i,:].detach().clone()]

                    adjusted_protos_label = {}

                    for label in agg_protos_label:
                        adjusted_protos_label = agg_protos_label

                local_logits = local_logits[:, 0:args.num_classes]
                _, y_hat = local_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if self.args.verbose and (batch_idx % 200 == 0) and (iter % 5 == 0):
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        args.curr_g_round+1, idx, iter, batch_idx * len(images), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item(), acc_val.item()))
                batch_loss['total'].append(loss.item())
                batch_loss['1'].append(loss_ce.item())
                if args.curr_g_round > 0:
                    batch_loss['2'].append(loss_mse.item())
            
            del labels, images, local_prototypes
            torch.cuda.empty_cache() 
            
            epoch_loss['total'].append(sum(batch_loss['total']) / len(batch_loss['total']))
            epoch_loss['1'].append(sum(batch_loss['1']) / len(batch_loss['1']))
            if args.curr_g_round > 0:
                epoch_loss['2'].append(sum(batch_loss['2']) / len(batch_loss['2']))

        epoch_loss['total'] = sum(epoch_loss['total']) / len(epoch_loss['total'])
        epoch_loss['1'] = sum(epoch_loss['1']) / len(epoch_loss['1'])
        if args.curr_g_round > 0:
            epoch_loss['2'] = sum(epoch_loss['2']) / len(epoch_loss['2'])

    
        # # Step 2: Test accuracy using the trained model with the test data self.testloader
        model.eval()
        correct = 0
        total = 0
        test_loss = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(args.device), labels.to(args.device)
                logits_outputs, _ = model(images)
                loss = criterion_ce(logits_outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(logits_outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            del labels, images
            torch.cuda.empty_cache()
            
        test_accuracy = 100 * correct / total
        test_avg_loss = test_loss / len(test_loader)

        print(f'| Global Round : {args.curr_g_round+1} | User: {idx} | Test Loss: {test_avg_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%')

        
        save_item(model, "client", f'model_{idx}', args.models_save)  

        del model, optimizer, train_loader, train_dataset, test_dataset, test_loader
        torch.cuda.empty_cache()
        gc.collect()

        return test_avg_loss, test_accuracy, adjusted_protos_label


    def train_local_model_DF(self, args, idx, model_name):
        params = get_lr_and_weight_decay(model_name, args.dataset)
        model = load_item("client", f'model_{idx}', args.models_save)

        model_rank_mapping = load_model_rank_mapping(args.models_save)

        model_rank = next((rank_id for rank_id, model_list in model_rank_mapping.items() if id in model_list), None)
        server_model = load_item("server", f'model_{model_rank}', args.models_save)
        
    
        train_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "train")
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.local_bs, shuffle=True)

        test_dataset = load_individual_client_dataset(self.args.client_dataset_save_path, idx, "test")
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=self.args.local_bs, shuffle=True)

        model.train()
        criterion_ce = nn.CrossEntropyLoss()
        local_logits = {}
        criterion_ce = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])

        for iter in range(args.local_train_ep):
            epoch_loss_ce = 0
            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(args.device), labels.to(args.device)
                if images.size(0) < 2: 
                    continue
                if args.curr_g_round > 0:
                    model.load_state_dict(server_model.state_dict())
                    local_logits, _ = model(images)
                else:
                    local_logits, _ = model(images)
                loss = criterion_ce(local_logits, labels)

                model.zero_grad()
                # loss.backward(retain_graph=True)
                loss.backward()
                optimizer.step()
                epoch_loss_ce += loss

                local_logits = local_logits[:, 0:args.num_classes]
                _, y_hat = local_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if self.args.verbose and (batch_idx % 200 == 0) and (iter % 5 == 0):
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        args.curr_g_round+1, idx, iter, batch_idx * len(images), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item(), acc_val.item()))
                    
            del labels, images
            torch.cuda.empty_cache() 
            gc.collect()

        # # Step 2: Test accuracy using the trained model with the test data self.testloader
        model.eval()
        correct = 0
        total = 0
        test_loss = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(args.device), labels.to(args.device)
                logits_outputs, _ = model(images)
                loss = criterion_ce(logits_outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(logits_outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            del labels, images
            torch.cuda.empty_cache()
            gc.collect()

        test_accuracy = 100 * correct / total
        test_avg_loss = test_loss / len(test_loader)

        print(f'| Global Round : {args.curr_g_round+1} | User: {idx} | Test Loss: {test_avg_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%')
    
        save_item(model, "client", f'model_{idx}', args.models_save)  

        del model, optimizer, train_loader, train_dataset, test_dataset, test_loader
        torch.cuda.empty_cache()
        gc.collect()

        return test_avg_loss, test_accuracy



def KD_server_model(args):
    rank_models = {}
    model_rank_mapping = load_model_rank_mapping(args.models_save)
    for idx in args.user_idx:
        client_model = load_item("client", f'model_{idx}', args.models_save)
        model_rank = next((rank_id for rank_id, model_list in model_rank_mapping.items() if idx in model_list), None)
        if model_rank is not None:
            if model_rank not in rank_models:
                rank_models[model_rank] = []
            rank_models[model_rank].append(client_model)

    for rank_id, models in rank_models.items():
        server_model = load_item("server", f'model_{rank_id}', args.models_save)

        # FedAvg: Aggregate client models of the same rank
        avg_flat_weights = torch.zeros_like(flatten_model_weights(server_model))

        for model in models:
            avg_flat_weights += flatten_model_weights(model)

        # Calculate the average of flattened weights
        avg_flat_weights /= len(models)

        # Update the server model with the aggregated weights
        unflatten_model_weights(avg_flat_weights, server_model)

        # Save the updated server model
        save_item(server_model, "server", f'model_{rank_id}', args.models_save)

    print("Server models updated with aggregated same-rank client models.")

def flatten_model_weights(model):
    # Flatten model weights into a 1D tensor
    return torch.cat([param.view(-1) for param in model.state_dict().values()])

def unflatten_model_weights(flat_weights, model):
    # Unflatten 1D tensor and load weights back to the model
    start = 0
    new_state_dict = model.state_dict()
    for name, param in new_state_dict.items():
        numel = param.numel()
        param.data.copy_(flat_weights[start:start + numel].view_as(param))
        start += numel
    model.load_state_dict(new_state_dict)

def Fedavg_of_local_model_dict(args, user_idx, num_data_points_list):
    avg_aggregate_model = None
    total_data_points = 0
    model_state_dicts = []
    local_model = None

    for idx in user_idx:
        # Load the client's local model
        local_model = load_item("client", f'model_{idx}', args.models_save)

        # Add the number of data points the client has (for weighted average)
        num_data_points = num_data_points_list[idx]
        total_data_points += num_data_points

        # Store the state_dict of the client's model and its data size for weighted averaging
        model_state_dicts.append((local_model.state_dict(), num_data_points))

    # Initialize the average model using the first client's model
    avg_aggregate_model = model_state_dicts[0][0].copy()

    # Initialize the average model parameters with zeros
    for key in avg_aggregate_model.keys():
        avg_aggregate_model[key] = torch.zeros_like(avg_aggregate_model[key])

    # Perform weighted averaging
    for state_dict, data_size in model_state_dicts:
        for key in avg_aggregate_model.keys():
            # Check if the tensor is of floating type before performing addition
            if avg_aggregate_model[key].dtype in [torch.float32, torch.float64]:
                # Weighted sum for floating point parameters
                avg_aggregate_model[key] += state_dict[key].float() * (data_size / total_data_points)
            else:
                # For non-float types (e.g., LongTensor), retain the original values (no averaging)
                avg_aggregate_model[key] = state_dict[key].clone()

    return avg_aggregate_model


def test_inference_new_het_lt(args, local_model_list, test_dataset, classes_list, user_groups_gt, global_protos=[]):
    """ Returns the test accuracy and loss.
    """
    loss, total, correct = 0.0, 0.0, 0.0
    loss_mse = nn.MSELoss()

    device = args.device
    criterion = nn.NLLLoss().to(device)

    classes_list = load_class_list_pkl_file(args.client_dataset_save_path)

    acc_list_g = []
    acc_list_l = []
    loss_list = []
    for idx in range(args.num_users):
        
        model = local_model_list[idx]
        model.to(args.device)
        testloader = DataLoader(DatasetSplit(test_dataset, user_groups_gt[idx]), batch_size=64, shuffle=True)

        # test (local model)
        model.eval()
        for batch_idx, (images, labels) in enumerate(testloader):
            images, labels = images.to(device), labels.to(device)
            model.zero_grad()
            outputs, protos = model(images)

            batch_loss = criterion(outputs, labels)
            loss += batch_loss.item()

            # prediction
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        acc = correct / total
        print('| User: {} | Global Test Acc w/o protos: {:.3f}'.format(idx, acc))
        acc_list_l.append(acc)

        # test (use global proto)
        if global_protos!=[]:
            for batch_idx, (images, labels) in enumerate(testloader):
                images, labels = images.to(device), labels.to(device)
                model.zero_grad()
                outputs, protos = model(images)

                # compute the dist between protos and global_protos
                a_large_num = 100
                dist = a_large_num * torch.ones(size=(images.shape[0], args.num_classes)).to(device)  # initialize a distance matrix
                for i in range(images.shape[0]):
                    for j in range(args.num_classes):
                        if j in global_protos.keys() and j in classes_list[idx]:
                            d = loss_mse(protos[i, :], global_protos[j][0])
                            dist[i, j] = d

                # prediction
                _, pred_labels = torch.min(dist, 1)
                pred_labels = pred_labels.view(-1)
                correct += torch.sum(torch.eq(pred_labels, labels)).item()
                total += len(labels)

                # compute loss
                proto_new = copy.deepcopy(protos.data)
                i = 0
                for label in labels:
                    if label.item() in global_protos.keys():
                        proto_new[i, :] = global_protos[label.item()][0].data
                    i += 1
                loss2 = loss_mse(proto_new, protos)
                if args.device == 'cuda':
                    loss2 = loss2.cpu().detach().numpy()
                else:
                    loss2 = loss2.detach().numpy()

            acc = correct / total
            print('| User: {} | Global Test Acc with protos: {:.5f}'.format(idx, acc))
            acc_list_g.append(acc)
            loss_list.append(loss2)

    return acc_list_l, acc_list_g, loss_list

def local_clients_test_accuracy(args, global_protos):
    loss, total, correct = 0.0, 0.0, 0.0
    loss_mse = nn.MSELoss()
    device = args.device
    criterion = nn.NLLLoss().to(device)
    acc_list_g = []
    acc_list_l = []
    loss_list = []

    classes_list_gt = load_class_list_pkl_file(args.client_dataset_save_path)

    for idx in range(args.num_users):
        model = load_item("client", f'model_{idx}', args.models_save)
        model.to(args.device)
        test_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "test")
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.local_bs, shuffle=True)
        print(f'idx: {idx} test_loader: {len(test_loader)}')
        classes_list = classes_list_gt[idx]
        model.eval()
        for batch_idx, (images, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            model.zero_grad()
            outputs, protos = model(images)

            batch_loss = criterion(outputs, labels)
            loss += batch_loss.item()

            # prediction
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        acc = correct / total
        print('| User: {} | Local Test Acc w/o protos: {:.3f}'.format(idx, acc))
        acc_list_l.append(acc)

        # test (use global proto)
        if global_protos!=[]:
            for batch_idx, (images, labels) in enumerate(test_loader):
                images, labels = images.to(device), labels.to(device)
                model.zero_grad()
                outputs, protos = model(images)

                a_large_num = 100
                dist = a_large_num * torch.ones(size=(images.shape[0], args.num_classes)).to(device)
                for i in range(images.shape[0]):
                    for j in range(args.num_classes):
                        j = int(j)
                        if j in global_protos and j in classes_list:
                            if isinstance(global_protos[j], torch.Tensor):
                                g_proto = global_protos[j].clone().detach().to(args.device)
                            else:
                                g_proto = global_protos[j][0].clone().detach().to(args.device)

                            d = loss_mse(protos[i], g_proto)
                            dist[i, j] = d

                # prediction
                _, pred_labels = torch.min(dist, 1)
                pred_labels = pred_labels.view(-1)
                correct += torch.sum(torch.eq(pred_labels, labels)).item()
                total += len(labels)

                # compute loss
                proto_new = copy.deepcopy(protos.data)
                i = 0
                for label in labels:
                    if label.item() in global_protos.keys():
                        proto_new[i, :] = global_protos[label.item()][0].data
                    i += 1
                loss2 = loss_mse(proto_new, protos)
                if args.device == 'cuda':
                    loss2 = loss2.cpu().detach().numpy()
                else:
                    loss2 = loss2.detach().cpu().numpy()

            acc = correct / total
            print('| User: {} | Global Test Acc with protos: {:.5f}'.format(idx, acc))
            acc_list_g.append(acc)
            loss_list.append(loss2)
        del model, test_dataset, test_loader
        torch.cuda.empty_cache()
        gc.collect()

    return acc_list_l, acc_list_g, loss_list

def draw_tSNE_Graph_server(args, algo_name):

    device = args.device
    data_dict = {}

    model = load_item("server", f'model', args.models_save)
    model.to(args.device)
    test_dataset = load_test_dataset(args.client_dataset_save_path)
    testloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.local_bs, shuffle=True)

    # test (local model)
    model.eval()
    for batch_idx, (images, labels) in enumerate(testloader):
        images, labels = images.to(device), labels.to(device)
        model.zero_grad()
        _, features = model(images)

        for i in range(len(labels)):
            if labels[i].item() in data_dict:
                data_dict[labels[i].item()].append(features[i, :])
            else:
                data_dict[labels[i].item()] = [features[i, :]]
    
    del model, test_dataset, testloader
    torch.cuda.empty_cache()
    gc.collect()

    features = []
    labels = []

    for label, feature_list in data_dict.items():
        for feature in feature_list:
            features.append(feature)
            labels.append(label)

    features = torch.stack(features, dim=0).detach().cpu()
    labels = np.array(labels)
    print(features.shape)

    # Save features and labels
    torch.save(features, os.path.join(args.models_save, f"features_{algo_name}_server.pth"))
    np.save(os.path.join(args.models_save, f"labels_{algo_name}_server.npy"), labels)

    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(features.view(features.shape[0], -1).detach().numpy())  # 将Tensor转换为NumPy数组

    plt.figure(figsize=(10, 10))

    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        class_indices = labels == label
        plt.scatter(reduced_features[class_indices, 0], reduced_features[class_indices, 1],
                    c=colors[i], label=label, alpha=0.7)

    plt.legend()
    plt.savefig(f'{args.models_save}/tSNE_plot_server.png', bbox_inches='tight')
    return data_dict

def plot_tSNE_from_saved_server(args, algo_name):
    features = torch.load(os.path.join(args.models_save, f"features_{algo_name}_server.pth"))
    labels = np.load(os.path.join(args.models_save, f"labels_{algo_name}_server.npy"))
    print(f"Loaded features shape: {features.shape}")

    # t-SNE reduction
    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(features.view(features.shape[0], -1).detach().numpy())

    # Plotting
    plt.figure(figsize=(10, 10))
    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        class_indices = labels == label
        plt.scatter(reduced_features[class_indices, 0], reduced_features[class_indices, 1],
                    c=colors[i], label=label, alpha=0.7)

    plt.legend()
    plt.savefig(f'{args.models_save}/tSNE_plot_loaded_server.png', bbox_inches='tight')

def draw_tSNE_Graph(args, algo_name):

    device = args.device
    data_dict = {}

    for idx in range(args.num_users):
        model = load_item("client", f'model_{idx}', args.models_save)
        model.to(args.device)
        test_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "test")
        testloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.local_bs, shuffle=True)

        # test (local model)
        model.eval()
        for batch_idx, (images, labels) in enumerate(testloader):
            images, labels = images.to(device), labels.to(device)
            model.zero_grad()
            _, features = model(images)

            for i in range(len(labels)):
                if labels[i].item() in data_dict:
                    data_dict[labels[i].item()].append(features[i, :])
                else:
                    data_dict[labels[i].item()] = [features[i, :]]
        
        del model, test_dataset, testloader
        torch.cuda.empty_cache()
        gc.collect()

    features = []
    labels = []

    for label, feature_list in data_dict.items():
        for feature in feature_list:
            features.append(feature)
            labels.append(label)
    features = torch.stack(features, dim=0).detach().cpu()
    labels = np.array(labels)
    print(features.shape)

    torch.save(features, os.path.join(args.models_save, f"features_{algo_name}.pth"))
    np.save(os.path.join(args.models_save, f"labels_{algo_name}.npy"), labels)

    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(features.view(features.shape[0], -1).detach().numpy())  # 将Tensor转换为NumPy数组

    plt.figure(figsize=(10, 10))

    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        class_indices = labels == label
        plt.scatter(reduced_features[class_indices, 0], reduced_features[class_indices, 1],
                    c=colors[i], label=label, alpha=0.7)

    plt.legend()
    plt.savefig(f'{args.models_save}/tSNE_plot.png', bbox_inches='tight')
    # plt.show()

    return data_dict

def plot_tSNE_from_saved(args, algo_name):
    """
    Load saved features and labels, perform t-SNE, and plot the graph.

    Args:
        plots_path (str): Directory containing saved features.pth and labels.npy.
    """
    # Load features and labels
    features = torch.load(os.path.join(args.models_save, f"features_{algo_name}.pth"))
    labels = np.load(os.path.join(args.models_save, f"labels_{algo_name}.npy"))
    print(f"Loaded features shape: {features.shape}")

    # t-SNE reduction
    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(features.view(features.shape[0], -1).detach().numpy())

    # Plotting
    plt.figure(figsize=(10, 10))
    unique_labels = np.unique(labels)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_labels)))

    for i, label in enumerate(unique_labels):
        class_indices = labels == label
        plt.scatter(reduced_features[class_indices, 0], reduced_features[class_indices, 1],
                    c=colors[i], label=label, alpha=0.7)

    plt.legend()
    plt.savefig(f'{args.models_save}/tSNE_plot_loaded.png', bbox_inches='tight')
    # plt.show()

def plot_tSNE_v2_from_saved(args, algo_name):
    # Load saved data
    features = torch.load(os.path.join(args.models_save, f"tsne_features_v2_{algo_name}.pth"))
    labels = np.load(os.path.join(args.models_save, f"tsne_labels_v2_{algo_name}.npy"))
    clients = np.load(os.path.join(args.models_save, f"tsne_clients_v2_{algo_name}.npy"))
    print(f"Loaded features shape: {features.shape}")

    # t-SNE reduction
    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(features.view(features.shape[0], -1).detach().numpy())

    # Plotting
    plt.figure(figsize=(8, 8))
    unique_clients = torch.unique(torch.tensor(clients))
    print(f'unique_clients: {unique_clients}')
    unique_labels = torch.unique(torch.tensor(labels))
    print(f'unique_labels: {unique_labels}')

    markers = ['o', '^', 's', 'D', 'v', 'p', 'h', '+', '*', 'x', '>', '<']
    colors = plt.cm.rainbow(torch.linspace(0, 1, len(unique_labels)))

    for i, client in enumerate(unique_clients):
        for j, label in enumerate(unique_labels):
            indices = (torch.tensor(clients) == client) & (torch.tensor(labels) == label)
            plt.scatter(reduced_features[indices, 0], reduced_features[indices, 1],
                        c=[colors[j]], edgecolor='white', marker=markers[i % len(markers)],
                        alpha=0.7, s=100)

    for j, label in enumerate(unique_labels):
        plt.scatter([], [], color=colors[j], marker='o', label=f'Class {label.item()}', s=100)

    for i, client in enumerate(unique_clients):
        plt.scatter([], [], color='black', marker=markers[i % len(markers)], label=f'Client {client.item()}', s=100)

    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., fontsize='large')
    plt.savefig(f'{args.models_save}/tSNE_plot_v2_loaded.png', bbox_inches='tight')
    # plt.show()


def draw_tSNE_Graph_v2(args, algo_name):
    features_dict = {}
    device = args.device

    for idx in range(args.num_users):
        model = load_item("client", f'model_{idx}', args.models_save)
        model.to(args.device)
        test_dataset = load_individual_client_dataset(args.client_dataset_save_path, idx, "test")
        testloader = torch.utils.data.DataLoader(test_dataset, batch_size=args.local_bs, shuffle=True)

        # test (local model)
        model.eval()

        class_dict = {}

        for batch_idx, (images, labels) in enumerate(testloader):
            images, labels = images.to(device), labels.to(device)
            model.zero_grad()
            _, features = model(images)
            features = features.cpu().detach()

            for i in range(len(labels)):
                if labels[i].item() in class_dict:
                    class_dict[labels[i].item()].append(features[i, :])
                else:
                    class_dict[labels[i].item()] = [features[i, :]]
        
        del model, test_dataset, testloader
        torch.cuda.empty_cache()
        gc.collect()

        features_dict[idx] = copy.deepcopy(class_dict)

    features = []
    labels = []
    clients = []

    for client, class_dict in features_dict.items():
        for label, feature_tensor in class_dict.items():
            features.extend(feature_tensor)
            labels.extend([label] * len(feature_tensor))
            clients.extend([client] * len(feature_tensor))

    features = torch.stack(features, dim=0).detach().cpu()

    os.makedirs(args.models_save, exist_ok=True)
    torch.save(features, os.path.join(args.models_save, f"tsne_features_v2_{algo_name}.pth"))
    np.save(os.path.join(args.models_save, f"tsne_labels_v2_{algo_name}.npy"), np.array(labels))
    np.save(os.path.join(args.models_save, f"tsne_clients_v2_{algo_name}.npy"), np.array(clients))

    tsne = TSNE(n_components=2, random_state=42)
    reduced_features = tsne.fit_transform(features.view(features.shape[0], -1).detach().numpy())
    plt.figure(figsize=(8, 8))

    unique_clients = torch.unique(torch.tensor(clients))
    print(f'unique_clients: {unique_clients}')
    unique_labels = torch.unique(torch.tensor(labels))
    print(f'unique_labels: {unique_labels}')

    markers = ['o', '^', 's', 'D', 'v', 'p', 'h', '+', '*', 'x', '>', '<']
    colors = plt.cm.rainbow(torch.linspace(0, 1, len(unique_labels)))

    for i, client in enumerate(unique_clients):
        for j, label in enumerate(unique_labels):
            indices = (torch.tensor(clients) == client) & (torch.tensor(labels) == label)
            plt.scatter(reduced_features[indices, 0], reduced_features[indices, 1],
                        c=[colors[j]], edgecolor='white', marker=markers[i % len(markers)],
                        alpha=0.7, s=100)

    for j, label in enumerate(unique_labels):
        plt.scatter([], [], color=colors[j], marker='o', label=f'Class {label.item()}', s=100)

    for i, client in enumerate(unique_clients):
        plt.scatter([], [], color='black', marker=markers[i % len(markers)], label=f'Client {client.item()}', s=100)

    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0., fontsize='large')
    plt.savefig(f'{args.models_save}/tSNE_plot_v2.png', bbox_inches='tight')

    return features_dict

             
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

from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def update_class_stats(predicted, labels, class_correct, class_total):
    """
    Helper method to update class-wise correct and total counts for a single batch.
    """
    correct_mask = (predicted == labels).squeeze()
    
    # Handle scalar case if batch_size is 1
    if correct_mask.ndim == 0:
        correct_mask = correct_mask.unsqueeze(0)

    for i in range(len(labels)):
        label = labels[i].item()
        if label not in class_total:
            class_total[label] = 0
            class_correct[label] = 0
        
        class_total[label] += 1
        if correct_mask[i].item():
            class_correct[label] += 1
            
    return class_correct, class_total

def print_class_report(class_correct, class_total):
    """
    Helper method to print the final class-wise accuracy report.
    """
    print("\n" + "="*40)
    print("      Class-wise Accuracy Report")
    print("="*40)
    
    sorted_classes = sorted(class_total.keys())
    
    for cls in sorted_classes:
        total = class_total[cls]
        if total > 0:
            correct = class_correct[cls]
            acc = 100 * correct / total
            print(f'Class {cls:<3}: {acc:6.2f}%  ({correct}/{total})')
        else:
            print(f'Class {cls:<3}:    N/A   (No samples)')
            
    print("="*40 + "\n")

def evaluate_clients_model(args, model, test_dataset, num_batches=1000):
    # Create DataLoader for the test dataset
    test_loader = DataLoader(test_dataset, batch_size=args.global_bs, shuffle=True)
    
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    # Global trackers
    correct = 0
    total = 0
    test_loss = 0
    batch_count = 0

    # Class-wise trackers
    class_correct = {}
    class_total = {}

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            if batch_count >= num_batches:
                break
        
            images, labels = images.to(args.device), labels.to(args.device)
            logits_outputs, _ = model(images)
            
            # Calculate Loss
            loss = criterion(logits_outputs, labels)
            test_loss += loss.item()
            
            # Get Predictions
            _, predicted = torch.max(logits_outputs.data, 1)
            
            # Update Global Stats
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # --- Call Helper Method 1 ---
            update_class_stats(predicted, labels, class_correct, class_total)

            batch_count += 1

    # Final Metrics
    accuracy = 100 * correct / total
    avg_loss = test_loss / batch_count
    
    print(f'Test Loss: {avg_loss:.4f}, Overall Test Accuracy: {accuracy:.2f}%')

    # --- Call Helper Method 2 ---
    print_class_report(class_correct, class_total)

    return accuracy, avg_loss
class LocalTest(object):

    def __init__(self, args, dataset, idxs):
        self.args = args
        self.testloader = self.test_split(dataset, list(idxs))
        self.device = args.device
        self.criterion = nn.NLLLoss().to(args.device)

    def test_split(self, dataset, idxs):
        idxs_test = idxs[:int(1 * len(idxs))]

        testloader = DataLoader(DatasetSplit(dataset, idxs_test),
                                 batch_size=64, shuffle=True)
        return testloader

    def get_result(self, args, idx, classes_list, model):
        # Set mode to train model
        model.eval()
        loss, total, correct = 0.0, 0.0, 0.0
        for batch_idx, (images, labels) in enumerate(self.testloader):
            images, labels = images.to(args.device), labels.to(args.device)
            model.zero_grad()
            outputs, protos = model(images)
            batch_loss = self.criterion(outputs, labels)
            loss += batch_loss.item()

            # prediction
            outputs = outputs[: , 0 : args.num_classes]
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        acc = correct / total

        return loss, acc

    def fine_tune(self, args, dataset, idxs, model):
        trainloader = self.test_split(dataset, list(idxs))
        device = args.device
        criterion = nn.NLLLoss().to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

        model.train()
        for i in range(args.ft_round):
            for batch_idx, (images, label_g) in enumerate(trainloader):
                images, labels = images.to(device), label_g.to(device)

                # compute loss
                model.zero_grad()
                log_probs, protos = model(images)
                loss = criterion(log_probs, labels)
                loss.backward()
                optimizer.step()

        return model.state_dict()

class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data, label = self.dataset[idx]
        return data, label, idx

class DatasetSplit(Dataset):
    """An abstract Dataset class wrapped around Pytorch Dataset class."""
    def __init__(self, dataset, idxs):
        self.train_dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.train_dataset[self.idxs[item]]
        # Clone and detach only the image tensor
        return image.clone().detach(), label
