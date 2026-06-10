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
import torch.nn.functional as F
from lib.utils import agg_func_FedProto
import torch.nn as nn
from sklearn.metrics import confusion_matrix

import torch.optim as optim
from lib.utils import load_item, load_individual_client_dataset, load_class_list_pkl_file, get_lr_and_weight_decay, save_item

class LocalUpdate(object):
    def __init__(self, args, train_dataset=None, train_idxs=None, public_dataset=None, test_dataset=None, test_idxs = None):
        self.args = args
        self.train_dataset = train_dataset
        self.train_idxs = train_idxs
        self.public_dataset = public_dataset
        self.public_batch_dataset_loader = torch.utils.data.DataLoader(public_dataset, batch_size=args.global_bs, shuffle=False)
        self.trainloader = self.get_trainloader(self.train_dataset, self.train_idxs)
        self.testloader = self.get_testloader(test_dataset, test_idxs)
        self.device = args.device
        self.criterion = nn.NLLLoss().to(self.device)
        
    def get_trainloader(self, dataset, idxs):
        train_loader = torch.utils.data.DataLoader(
            DatasetSplit(dataset, idxs), batch_size=self.args.local_bs, shuffle=True)
        return train_loader
    
    def get_testloader(self, test_dataset, test_idxs):
        
        test_loader = torch.utils.data.DataLoader(
            DatasetSplit(test_dataset, test_idxs), batch_size=self.args.local_bs, shuffle=True)
        return test_loader

    def train_local_model(self, args, idx, global_protos, model, global_round, lr_wd_log):
        model.train()
        epoch_loss = {'total': [], '1': [], '2': []}
        local_logits = {}
        criterion_ce = nn.CrossEntropyLoss()
        criterion_mse = nn.MSELoss()
        print(f"idx: {idx} lr: {lr_wd_log[idx]['learning_rate']} wd: {lr_wd_log[idx]['weight_decay']}")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr_wd_log[idx]['learning_rate'], weight_decay=lr_wd_log[idx]['weight_decay'])
        dataset_sizes = {}  
        good = True
        for iter in range(args.local_train_ep):
            batch_loss = {'total': [], '1': [], '2': []}
            agg_protos_label = {}
            epoch_loss_ce = 0
            for batch_idx, (images, label_g) in enumerate(self.trainloader):
            
                images, labels = images.to(args.device), label_g.to(args.device)
                if images.size(0) < 2:  
                    continue

                local_logits, local_prototypes = model(images)
                
                loss_ce = criterion_ce(local_logits, labels)
                loss_mse = 0
                loss = None

                if global_round > 0:
                    for i in range(len(labels)):
                        label = labels[i].item()
                        if label in global_protos:
                            if isinstance(global_protos[label], torch.Tensor):
                                proto = global_protos[label].clone().detach().to(args.device)
                            else:
                                proto = global_protos[label][0].clone().detach().to(args.device)
                            loss_mse += criterion_mse(local_prototypes[i], proto)
                    loss_mse = torch.tensor(loss_mse / local_prototypes.size(0), device=args.device) 
                    loss = loss_ce + args.epsilon * loss_mse
                else:
                    loss = loss_ce

                model.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()
                epoch_loss_ce += loss

                if iter == 0:
                    for label in labels:
                        label = label.item()
                        if label in dataset_sizes:
                            dataset_sizes[label] += 1
                        else:
                            dataset_sizes[label] = 1


                if iter == (args.local_train_ep - 1):
                    for i in range(len(labels)):
                        if label_g[i].item() in agg_protos_label:
                            agg_protos_label[label_g[i].item()].append(local_prototypes[i,:])
                            # print(local_prototypes[i,:].dim(), local_prototypes[i,:].shape)
                        else:
                            if good:
                                print(f'local_prototypes[i,:]: {local_prototypes[i,:].shape}')
                                good=False
                            agg_protos_label[label_g[i].item()] = [local_prototypes[i,:]]


                local_logits = local_logits[:, 0:args.num_classes]
                _, y_hat = local_logits.max(1)
                acc_val = torch.eq(y_hat, labels.squeeze()).float().mean()

                if self.args.verbose and (batch_idx % 200 == 0) and (iter % 5 == 0):
                    print('| Global Round : {} | User: {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.3f} | Acc: {:.3f}'.format(
                        global_round+1, idx, iter, batch_idx * len(images), len(self.trainloader.dataset), 100. * batch_idx / len(self.trainloader), loss.item(), acc_val.item()))
                batch_loss['total'].append(loss.item())
                batch_loss['1'].append(loss_ce.item())
                if global_round > 0:
                    batch_loss['2'].append(loss_mse.item())

            epoch_loss['total'].append(sum(batch_loss['total']) / len(batch_loss['total']))
            epoch_loss['1'].append(sum(batch_loss['1']) / len(batch_loss['1']))
            if global_round > 0:
                epoch_loss['2'].append(sum(batch_loss['2']) / len(batch_loss['2']))

        epoch_loss['total'] = sum(epoch_loss['total']) / len(epoch_loss['total'])
        epoch_loss['1'] = sum(epoch_loss['1']) / len(epoch_loss['1'])
        if global_round > 0:
            epoch_loss['2'] = sum(epoch_loss['2']) / len(epoch_loss['2'])

        # Step 2: Test accuracy using the trained model with the test data self.testloader
        model.eval()
        correct = 0
        total = 0
        test_loss = 0
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)
                logits_outputs, _ = model(images)
                loss = criterion_ce(logits_outputs, labels)
                test_loss += loss.item()
                _, predicted = torch.max(logits_outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        test_accuracy = 100 * correct / total
        avg_loss = test_loss / len(self.testloader)
        print(f'| Global Round : {global_round+1} | User: {idx} | Test Loss: {avg_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%')

        # Step 3: Infer on public dataset to get logits
        model.eval()
        local_logits = {}
        total_samples = 0
        correct_predictions = 0
        class_distribution = Counter()
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(self.public_batch_dataset_loader):
                class_distribution.update(labels.cpu().numpy())
                images, labels = images.to(self.device), labels.to(self.device)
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
    
        accuracy = correct_predictions / total_samples
        print(f'Overall accuracy of clients model on public subset data: {accuracy * 100:.2f}%')
        save_item(model, "client", f'model_{idx}', args.models_save)
        return model, avg_loss, test_accuracy, agg_protos_label, local_logits, dataset_sizes

    def update_weights_fedAvg_base(self, model, global_round):
        # Set mode to train model
        model.train()
        epoch_loss = []

        # Set optimizer for the local updates
        if self.args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr,
                                        momentum=0.5)
        elif self.args.optimizer == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=self.args.lr,
                                         weight_decay=1e-4)

        for iter in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                images, labels = images.to(self.device), labels.to(self.device)

                model.zero_grad()
                log_probs = model(images)
                loss = self.criterion(log_probs, labels)
                loss.backward()
                optimizer.step()

                if self.args.verbose and (batch_idx % 10 == 0):
                    print('| Global Round : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        global_round, iter, batch_idx * len(images),
                        len(self.trainloader.dataset),
                        100. * batch_idx / len(self.trainloader), loss.item()))
                self.logger.add_scalar('loss', loss.item())
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))

        return model.state_dict(), sum(epoch_loss) / len(epoch_loss)

    def train_local_model_fedAvg(self, args, idx, global_protos, model, global_round, lr_wd_log):
        model.train()
        epoch_loss = {'total': [], '1': [], '2': []}
        local_logits = {}

        criterion_ce = nn.NLLLoss().to(self.device)

        print(f"idx: {idx} lr: {lr_wd_log[idx]['learning_rate']} wd: {lr_wd_log[idx]['weight_decay']}")

        optimizer = torch.optim.Adam(model.parameters(), lr=lr_wd_log[idx]['learning_rate'], weight_decay=lr_wd_log[idx]['weight_decay']) 

        epoch_loss = []
        for iter in range(args.local_train_ep):
            batch_loss = {'total': [], '1': [], '2': []}
            agg_protos_label = {}
            batch_loss = []
            for batch_idx, (images, label_g) in enumerate(self.trainloader):
            
                images, labels = images.to(args.device), label_g.to(args.device)
                if images.size(0) < 2:  
                    continue

                model.zero_grad()
                log_probs, x1 = model(images)
                loss = criterion_ce(log_probs, labels)
                loss.backward()
                optimizer.step()

                if (self.args.verbose and (batch_idx % 200 == 0)):
                    print('| Global Round : {} | Local Epoch : {} | [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                        global_round, iter, batch_idx * len(images),
                        len(self.trainloader.dataset),
                        100. * batch_idx / len(self.trainloader), loss.item()))
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss)/len(batch_loss))

        training_loss = sum(epoch_loss) / len(epoch_loss)

        # Step 2: Test accuracy using the trained model with the test data self.testloader
        model.eval()
        correct = 0
        total = 0
        test_loss = 0
        with torch.no_grad():
            for images, labels in self.testloader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs, x1 = model(images)
                batch_loss = self.criterion(outputs, labels)
                _, pred_labels = torch.max(outputs, 1)
                pred_labels = pred_labels.view(-1)
                correct += torch.sum(torch.eq(pred_labels, labels)).item()
                total += len(labels)

        test_accuracy = 100 * correct / total
        avg_loss = test_loss / len(self.testloader)
        print(f'| Global Round : {global_round} | User: {idx} | Test Loss: {avg_loss:.4f} | Test Accuracy: {test_accuracy:.2f}%')

        save_item(model, "client", f'model_{idx}', args.models_save)
        return model.state_dict(), training_loss, test_accuracy

    def inference_fedAvg(self, model):
        """ Returns the inference accuracy and loss.
        """
        model.to(self.device)
        model.eval()
        loss, total, correct = 0.0, 0.0, 0.0

        for batch_idx, (images, labels) in enumerate(self.testloader):
            images, labels = images.to(self.device), labels.to(self.device)

            # Inference
            outputs, x1 = model(images)
            batch_loss = self.criterion(outputs, labels)
            loss += batch_loss.item()

            # Prediction
            _, pred_labels = torch.max(outputs, 1)
            pred_labels = pred_labels.view(-1)
            correct += torch.sum(torch.eq(pred_labels, labels)).item()
            total += len(labels)

        accuracy = correct/total
        return accuracy, loss
    
    def update_local_model(self, args, idx, global_logits, model, test_dataset, public_subset, lr_wd_log):

        public_loader = torch.utils.data.DataLoader(IndexedDataset(public_subset), args.global_bs, shuffle=True)

        model.train()
        epoch_loss = {}
        local_logits = {}

        optimizer = torch.optim.Adam(model.parameters(), lr=lr_wd_log[idx]['learning_rate'], weight_decay=lr_wd_log[idx]['weight_decay'])
        loss = None

        criterion_ce = nn.CrossEntropyLoss()
        criterion_kl = nn.KLDivLoss(reduction='batchmean')

        global_logits = torch.tensor(global_logits, dtype=torch.float32)

        for iter in range(self.args.local_trn_g_data):
            batch_loss = {}
            for batch_idx, (images, labels, indices) in enumerate(public_loader):  # Using _ since labels are not needed
                images = images.to(self.device)

                # loss1: cross-entropy loss, loss2: proto distance loss
                model.zero_grad()
                local_logits, features = model(images)

                # Get corresponding global logits for the batch
                start_idx = batch_idx * args.local_bs

                batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])

                if start_idx >= len(global_logits):
                    break

                if batch_logits.size(0) != local_logits.size(0):
                    batch_logits = batch_logits[:local_logits.size(0)]

                # Calculate the cross-entropy loss
                pseudo_labels = torch.argmax(batch_logits, dim=1)

                local_logits_temp = local_logits / args.temperature  # Scale local logits with temperature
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
        save_item(model, "client", f'model_{idx}', args.models_save)
        return model, optimizer, loss, acc_val

def train_global_model(args, global_logits, global_protos, public_subset, global_model, test_dataset, global_round):
    global_model.train()
    global_model.to(args.device)

    public_subset = IndexedDataset(public_subset)
    public_loader = torch.utils.data.DataLoader(public_subset, args.global_bs, shuffle=True)
    total_samples = len(public_subset)
    
    params  = get_lr_and_weight_decay(args.global_model_name, args.dataset)
    optimizer = optim.Adam(global_model.parameters(), lr=params['learning_rate'], weight_decay=params['weight_decay'])
    criterion_ce = nn.CrossEntropyLoss(reduction='none') 
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    criterion_mse = nn.MSELoss()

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
            local_logits_temp = logits_output / args.temperature
            batch_logits = torch.stack([global_logits[i].clone().detach().to(args.device) for i in indices])
            pseudo_labels = torch.argmax(batch_logits, dim=1)
            
            # CE Loss
            ce_loss = criterion_ce(local_logits_temp, pseudo_labels)

            # KL loss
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
            kd_loss = kl_loss + ce_loss.mean()
            loss = kd_loss * args.theta + (1 - args.theta) * proto_mse_loss
            
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        if epoch % 2 == 0:
            print(f'Epoch [{epoch+1}/{args.global_epochs}], Loss: {epoch_loss:.4f}')
    
    test_accuracy, avg_loss = evaluate_global_model(args, global_model, test_dataset)

    # Extract logits for public_subset using the global_model after training
    global_model.eval()
    extracted_logits = []
    with torch.no_grad():
        for batch_idx, (images, labels, indices) in enumerate(public_loader):  
            images = images.to(args.device)
            logits_output, _ = global_model(images)  # raw
            logits_output = logits_output / args.temperature  # add temperature
            softmax_output = F.softmax(logits_output, dim=1)  # apply softmax
            extracted_logits.extend(softmax_output.cpu().numpy())

    save_item(global_model, 'server', f'model', args.models_save)
    return global_model.state_dict(), optimizer, loss, extracted_logits, test_accuracy 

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
    return acc_list_l, acc_list_g, loss_list

def test_inference_fedAvg(args, model, test_dataset):
    """ Returns the test accuracy and loss.
    """
    #args.device = torch.device('cuda' if torch.cuda.is_available() and args.gpu else 'cpu')
    print(f"Device: {args.device}")
    model.to(args.device)
    model.eval()

    loss, total, correct = 0.0, 0.0, 0.0

    criterion = nn.NLLLoss().to(args.device)
    testloader = DataLoader(test_dataset, batch_size=16,
                            shuffle=False)

    all_preds = []
    all_labels = []

    for batch_idx, (images, labels) in enumerate(testloader):
        images, labels = images.to(args.device), labels.to(args.device)

        # Inference
        outputs, x1 = model(images)
        batch_loss = criterion(outputs, labels)
        loss += batch_loss.item()

        # Prediction
        _, pred_labels = torch.max(outputs, 1)
        pred_labels = pred_labels.view(-1)
        correct += torch.sum(torch.eq(pred_labels, labels)).item()
        total += len(labels)

        all_preds.extend(pred_labels.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    # cm = confusion_matrix(all_labels, all_preds)
    # print(f"Confusion Matrix: {cm}")

    accuracy = correct/total
    return accuracy, loss

def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg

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
            images, labels = images.to(self.device), labels.to(self.device)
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
