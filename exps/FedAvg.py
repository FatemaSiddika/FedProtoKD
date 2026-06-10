import sys
import os
import copy
import sys
import pandas as pd
import time
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import random
from pathlib import Path
import torch.nn.functional as F
from collections import Counter
import torch.utils.model_zoo as model_zoo
from lib.options import args_parser
from lib.update_base import *
from lib.update import draw_tSNE_Graph, plot_tSNE_from_saved, draw_tSNE_Graph_v2, plot_tSNE_v2_from_saved
from lib.utils import *
from lib.models.resnet import resnet34FedAvg, resnet34Learnable
from lib.models.models import Hypernetwork
from FLServer import *
from datetime import datetime
import psutil
import subprocess
import gc
from collections import defaultdict

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',

    'resnet18Learnable': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34Learnable': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50Learnable': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101Learnable': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152Learnable': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
    'mobilenet_v2': 'https://download.pytorch.org/models/mobilenet_v2-b0353104.pth',
}

def FedProto_modelheter(args, global_model, train_dataset, test_dataset, user_groups, user_groups_lt, local_model_list, classes_list, public_dataset, model_log):
    global_model_state = g_optimizer = g_loss = local_optimizer = c_optimizer = local_losses = local_model_dict = global_protos = None
    train_loss, train_accuracy, global_protos = [], [], []
    g_model_test_accu = []
    clients_avg_test_accu_all_rounds = []
    lr_wd_log = retrieve_lr_wd_from_log(model_log, args.dataset)
    print(f'lr_wd_log: {lr_wd_log}')

    user_number = int(args.num_users * args.frac)
    user_idx = random.sample(range(args.num_users), user_number)
    print(f'user_idx: {user_idx}')

    global_model_test_accuracy, global_round_min_gap, global_round_max_min_gap, global_round_class_wise_margin = [], [], [], []

    round_clients_loss, round_clients_accu = [], []
    global_model_test_acc = []

    local_datasize = []
    for user_idx_size in sorted(user_groups_lt.keys()):
        count = len(user_groups_lt[user_idx_size])
        print(f"Client {user_idx_size}: {count} samples")
        local_datasize.append(count)


    for round in range(args.rounds):
        args.curr_g_round = round
        print("--" * 40)
        print(f"Global Round {round + 1}/{args.rounds}")
        print("--" * 40)

        local_weights, local_losses, local_loss, local_protos, local_logits = [], [], [], {}, []
        dataset_sizes = {} 
        hypernetwork = None
        clients_loss = {}
        clients_test_acc = {}

        round_clients_test_acc, round_clients_test_loss = {}, {}
        local_weights = []
        for idx in user_idx:
            w, loss, acc, protos, logits, local_dataset_sizes = None, None, None, None, None, None
            local_model = LocalUpdate(args=args, train_dataset=train_dataset, train_idxs=user_groups[idx], public_dataset=public_dataset, test_dataset = test_dataset, test_idxs=user_groups_lt[idx])
            w, loss, test_acc = local_model.train_local_model_fedAvg(args, idx, global_protos, model=copy.deepcopy(local_model_list[idx]), global_round=round, lr_wd_log = lr_wd_log)
            clients_loss[idx] = loss
            clients_test_acc[idx] = test_acc
            local_weights.append(copy.deepcopy(w))
            local_losses.append(copy.deepcopy(loss))

        clients_avg_test_acc = sum(clients_test_acc.values()) / len(clients_test_acc)
        print(f'clients_test_acc: {clients_test_acc}')
        print(f'rounds {round+1} clients local test accuracy: {clients_avg_test_acc}')
        clients_avg_test_accu_all_rounds.append(clients_avg_test_acc)
        
        loss_avg = sum(local_losses) / len(local_losses)
        train_loss.append(loss_avg)

        global_weights = average_weights_vanilla(local_weights)
        global_model.load_state_dict(global_weights)

        g_test_acc, list_loss = [], []
        global_model.eval()
        for idx in user_idx:
            local_model = LocalUpdate(args=args, train_dataset=train_dataset, train_idxs=user_groups[idx], public_dataset=public_dataset, test_dataset = test_dataset, test_idxs=user_groups_lt[idx])
            acc, loss = local_model.inference_fedAvg(model=global_model)
            g_test_acc.append(acc)
            list_loss.append(loss)
        g_model_test_accu.append(sum(g_test_acc)/len(g_test_acc))

        for idx in user_idx:
            local_model_list[idx].load_state_dict(global_weights)

        print("\nEach rounds: local training, do fedavg in the server, do test on the global model with local data and then avg") 
        print(f'Avg Training Stats after {round} global rounds:')
        print('Global Model Test Accuracy: {:.2f}% \n'.format(100*g_model_test_accu[-1]))

        server_test_acc, test_loss = test_inference_fedAvg(args, global_model, test_dataset)
        print("|----Global Test Accuracy: {:.2f}".format(100*server_test_acc))
        global_model_test_acc.append(server_test_acc)

    print(f' \n Fed Main paper Results after {args.rounds} global rounds of training:')

    print("\nglboal model with test data after all rounds, so only one test")
    print(f'|---- Test Accuracy:{global_model_test_acc}')

    print(f'\nMe: do local trining and then test on own clients data and avg all rounds')
    print(f'clients all rounds avg test accuracy: {clients_avg_test_accu_all_rounds}')
    print(f'clients all rounds avg train loss: {train_loss}')

    csv_filename = os.path.join(args.models_save, "test_results.csv")
    test_frame = pd.DataFrame({
        'local_test_accu': clients_avg_test_accu_all_rounds, 
        'global_model_test_acc_global_test_data': global_model_test_acc
    })
    test_frame.to_csv(csv_filename, sep=',', index=False)
    print(f"Test results saved to {csv_filename}")

if __name__ == '__main__':
    start_time = time.time()

    args = args_parser()
    exp_details(args)

    current_path = os.path.dirname(os.path.abspath(__file__))
    print(f'current_path: {current_path}')
    root_path = os.path.dirname(current_path)
    print(f'root_path: {root_path}')
    date = datetime.now()
    current_date_hour = date.strftime('%Y_%m_%d_%H_%M_%S')
    random_number = random.randint(1, 1000)
    args.models_save = os.path.join(root_path, 'data','models_save', f'FedAvg_{args.dataset}_{current_date_hour}_{random_number}')
    
    os.makedirs(args.models_save, exist_ok=True)
    print(f'args.models_save: {args.models_save}')

    args.client_dataset_save_path = os.path.join(root_path, 'data', 'dataset_splits', f'{args.dataset}_{args.alpha}_{args.data_pathological}_{args.ways}')
    os.makedirs(args.client_dataset_save_path, exist_ok=True)
    print(f'args.client_dataset_save_path: {args.client_dataset_save_path}')
    args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'args.device: {args.device}')

    args.public_subset_size = 5000

    args.device = torch.device(args.device)

    if args.device == 'cuda':
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed(args.seed)
        torch.manual_seed(args.seed)
    else:
        torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Load dataset and user groups
    # train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset = get_dataset(args)

  # split dataset among user and save to directory
    if not os.listdir(args.client_dataset_save_path):
        train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset = get_dataset(args)
        save_data(args, train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset)
    else:
        print(f"The directory {args.client_dataset_save_path} is not empty.")

        user_groups = load_pkl_file(args.client_dataset_save_path, "user_groups")
        user_groups_lt = load_pkl_file(args.client_dataset_save_path, "user_groups_lt")
        classes_list = load_pkl_file(args.client_dataset_save_path, "classes_list")
        classes_list_gt = load_pkl_file(args.client_dataset_save_path, "classes_list_gt")
        
        test_dataset =  load_test_dataset(args.client_dataset_save_path)
        public_dataset = load_public_dataset(args.client_dataset_save_path)
        train_dataset = load_train_dataset(args.client_dataset_save_path)

    # Build models
    local_model_list, model_choices = {}, []
    model_log = defaultdict(str)
    model_choices = [resnet34FedAvg, resnet34FedAvg, resnet34FedAvg, resnet34FedAvg, resnet34FedAvg, resnet34FedAvg]
    args.IsHomogeneousModel = 1
    if args.IsHomogeneousModel:
        model_choices = [resnet34FedAvg]  

    for idx in range(args.num_users):
        model_fn = random.choice(model_choices)
        model_name = model_fn.__name__
        print(f'{idx}: {model_name}')

        local_model = model_fn(args, pretrained=False, num_classes=args.num_classes)
        
        base_model_name = model_name.replace("FedAvg", "")
        model_log[idx] = base_model_name.lower()  

        if args.IsPretrained:
            print(f'args.IsPretrained: {args.IsPretrained}')
            initial_weight = model_zoo.load_url(model_urls[model_name])
            initial_weight_1 = local_model.state_dict()
            for key in initial_weight.keys():
                if key.startswith('fc.') or key.startswith('conv1') or key.startswith('bn1') or key.startswith('projection'):
                    initial_weight[key] = initial_weight_1[key]

            local_model.load_state_dict(initial_weight, strict=False)

        local_model.to(args.device)
        local_model_list[idx] = local_model

    global_model = resnet34FedAvg(args, pretrained=False, num_classes=args.num_classes)
    
    FedProto_modelheter(args, global_model, train_dataset, test_dataset, user_groups, user_groups_lt, local_model_list, classes_list, public_dataset, model_log)

