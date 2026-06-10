import sys
import os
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
from collections import Counter
import torch.utils.model_zoo as model_zoo
from lib.options import args_parser
from lib.update import *
from lib.utils import *
from lib.TGP import TGP, update_Gen, global_protos_max_gap
from lib.models.resnet import resnet18, resnet34, resnet50, resnet101, resnet152, resnet18Learnable, resnet34Learnable, resnet50Learnable, resnet101Learnable, resnet152Learnable
from lib.models.models import Hypernetwork, googlenet
from lib.models.mobilenet_v2 import mobilenet_v2
from FLServer import *
from datetime import datetime
import psutil
import subprocess
import random
import gc
from collections import defaultdict


lib_dir = (Path(__file__).parent / ".." / "lib").resolve()
if str(lib_dir) not in sys.path:
    sys.path.insert(0, str(lib_dir))
mod_dir = (Path(__file__).parent / ".." / "lib" / "models").resolve()
if str(mod_dir) not in sys.path:
    sys.path.insert(0, str(mod_dir))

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

def FedProto_modelheter(args):

    train_loss, global_protos = [], []
    model_type_mapping = load_model_type_mapping(args.models_save)

    global_model_test_accuracy, global_round_min_gap, global_round_max_min_gap, global_model_test_loss= [], [], [], []

    TGP(args)

    b4_gen_min_margin, b4_gen_max_min_margin, b4_gen_all_marin = [], [], []
    afr_gen_min_margin, aft_gen_max_min_margin, aft_gen_all_marin = [], [], []
    all_class_variances, all_final_class_variances = [], []
    clients_test_acc, clients_test_loss = [], []

    for round in range(args.rounds):
        args.curr_g_round = round
        print("--" * 40)
        print(f"Global Round {round + 1}/{args.rounds}")
        print("--" * 40)

        local_loss, local_protos, local_logits = [], {}, []
        max_of_min_gap = 0.0
        public_dataset = load_public_dataset(args.client_dataset_save_path)
        if global_protos:
            min_gap, max_of_min_gap, gap = global_protos_max_min_gap(args, global_protos)
        
        round_clients_test_acc, round_clients_test_loss = {}, {}
        
        user_number = int(args.num_users * args.frac)
        user_idx = random.sample(range(args.num_users), user_number)
        print(f'Global round: {round}, user_idx: {user_idx}')

        for idx in user_idx:
            global_protos_copy = copy.deepcopy(global_protos)
            loss, protos, logits =None, None, None
            local_model = LocalUpdate(args)
            model_name = model_type_mapping[str(idx)]
            test_avg_loss, test_accuracy, protos, logits = local_model.train_local_model_FedEKD(args, idx, max_of_min_gap, global_protos_copy, model_name, public_dataset)

            round_clients_test_loss[idx] = test_avg_loss
            round_clients_test_acc[idx] = test_accuracy

            local_protos[idx] = agg_func_FedProto(protos)
            #local_loss.append(copy.deepcopy(loss['total']))
            local_logits.append(logits)

            del local_model
            del protos
            del logits
            torch.cuda.empty_cache()
            gc.collect()
 
        mean_test_acc = sum(round_clients_test_acc.values()) / len(round_clients_test_acc)
        mean_test_loss = sum(round_clients_test_loss.values()) / len(round_clients_test_loss)

        print(f"Mean Test Accuracy in round: {round+1}: {mean_test_acc:.2f}%")
        print(f"Mean Test Loss in round: {round+1}: {mean_test_loss:.2f}")

        clients_test_acc.append(mean_test_acc)
        clients_test_loss.append(mean_test_loss)

        # Step 2: aggregate logits and prototypes
        b4_gen_min_gap, b4_gen_max_gap, b4_gen_class_wise_gap, global_protos, class_variances, final_class_variances = update_Gen(args, local_protos, local_logits)
        b4_gen_min_margin.append(b4_gen_min_gap)
        b4_gen_max_min_margin.append(b4_gen_max_gap)
        b4_gen_all_marin.append(b4_gen_class_wise_gap)

        all_class_variances.append(class_variances)
        all_final_class_variances.append(final_class_variances)

        min_gap, max_of_min_gap, class_wise_gap = global_protos_max_gap(args, global_protos)

        afr_gen_min_margin.append(min_gap)
        aft_gen_max_min_margin.append(max_of_min_gap)
        aft_gen_all_marin.append(class_wise_gap)        
        save_item(global_protos, "TGP", 'global_protos', args.models_save)
        
        # global_logits = aggregate_logits(args, local_logits, args.num_classes)  
        global_logits =  aggregate_logits_corrected(args, local_logits, args.num_classes, plot_analysis = True, round=round)    # corrected before CCGRID Nov 30, 2025
       
        save_item(global_logits, "Server", f'global_logits_{args.curr_g_round}', args.models_save)
        save_item(global_protos, "Server", f'global_protos_{args.curr_g_round}', args.models_save)
        save_item(local_logits, "Clients", f'local_logits_{args.curr_g_round}', args.models_save)
        save_item(local_protos, "Clients", f'local_protos_{args.curr_g_round}', args.models_save)

        # Step 3: Filter the public dataset using global prototypes and logits
        global_model = load_item("server", f'model', args.models_save)
        filtered_public_subset, global_logits, selected_distance = filter_public_data(args, global_model, public_dataset, global_protos, global_logits, round)
        ce_loss_sample_factor = torch.zeros(0)
        if round > 0:
            ce_loss_sample_factor = maximize_and_adaptively_reduce_loss(args, selected_distance)

        # Step 4: Train the global model with aggregated logits and prototypes
        print('--' * 40)
        print(f'Train the global model with aggregated logits and prototypes ~~')
        extracted_logits_from_global_model = None

        global_round_min_gap.append(min_gap)
        global_round_max_min_gap.append(max_of_min_gap)

        extracted_logits_from_global_model, test_accuracy, avg_test_loss = train_global_model_FedEKD_CE_loss(args, global_model, max_of_min_gap, global_logits, global_protos, filtered_public_subset, ce_loss_sample_factor)  
        global_model_test_accuracy.append(test_accuracy)
        global_model_test_loss.append(avg_test_loss)

        max_acc = 0.0
        print("Server accuracy:")
        for i, (acc, loss) in enumerate(zip(global_model_test_accuracy, global_model_test_loss)):
            max_acc = max(max_acc, acc)
            print(f"Round: [{i}]  Acc: {acc:.4f}   Max Acc: {max_acc:.4f}   Loss: {loss:.4f}")


        copy_of_global_logits= copy.deepcopy(extracted_logits_from_global_model)
        torch.save(copy_of_global_logits, os.path.join(args.models_save, f'server_model_logits_round_{round}.pt'))

        if round == args.rounds-1:
            feature_dict_1 = draw_tSNE_Graph(args, "FedProtoKD")
            plot_tSNE_from_saved(args, "FedProtoKD")

            feature_dict_2 = draw_tSNE_Graph_v2(args, "FedProtoKD")
            plot_tSNE_v2_from_saved(args, "FedProtoKD")

            feature_dict_3 = draw_tSNE_Graph_server(args, "FedProtoKD")
            plot_tSNE_from_saved_server(args, "FedProtoKD")

            save_protos(args, "FedProtoKD")

        # Step 5: Send the aggregated logits, public data, and global prototypes to clients for further training
        print('--' * 40)
        print(f'Update local model with)global logits~~')
        for idx in user_idx:
            local_model_instance = LocalUpdate(args)
            model_name = model_type_mapping[str(idx)]
            if args.CE_adjust_clients_KD:
                local_model_instance.update_local_model_FedProtoKD(args, idx, extracted_logits_from_global_model, model_name, filtered_public_subset, ce_loss_sample_factor)
            else:
                local_model_instance.update_local_model(args, idx, extracted_logits_from_global_model, model_name, filtered_public_subset)
            del local_model_instance
            torch.cuda.empty_cache()

        if round == args.rounds-1:
            save_protos(args, "FedProtoKD_update")
            

        del public_dataset, filtered_public_subset
        torch.cuda.empty_cache()
        gc.collect()

        print("Round | Accuracy | Max Acc (till now) | Loss")
        print("----------------------------------------------")
        max_acc_so_far = 0.0
        for i, (acc, loss) in enumerate(zip(clients_test_acc, clients_test_loss)):
            max_acc_so_far = max(max_acc_so_far, acc)
            print(f"{i:5d} | {acc:.4f}   | {max_acc_so_far:.4f}            | {loss:.4f}")

    print(f'{args.output_file}_global_model_test_accuracy = {global_model_test_accuracy}')
    print(f'max server accu: {max(global_model_test_accuracy)}')
    print(f'max client accu: {max(clients_test_acc)}')

    global_round_max_min_gap = [tensor.to('cpu').item() if isinstance(tensor, torch.Tensor) else tensor for tensor in global_round_max_min_gap]
    global_round_min_gap = [tensor.to('cpu').item() if isinstance(tensor, torch.Tensor) else tensor for tensor in global_round_min_gap]

    # Now you can print the lists without the cuda information
    print(f'{args.output_file}_global_round_max_min_gap = {global_round_max_min_gap}')
    print(f'{args.output_file}_global_round_min_gap = {global_round_min_gap}')

    # Print the lists
    print("b4_gen_min_margin:", b4_gen_min_margin)
    print("b4_gen_max_min_margin:", b4_gen_max_min_margin)
    print("b4_gen_all_marin:", b4_gen_all_marin)

    print("all_class_variances:", all_class_variances)
    print("all_final_class_variances:", all_final_class_variances)

    print("afr_gen_min_margin:", afr_gen_min_margin)
    print("aft_gen_max_min_margin:", aft_gen_max_min_margin)
    print("aft_gen_all_marin:", aft_gen_all_marin)

    max_acc = 0.0
    print("Server accuracy:")
    for i, (acc, loss) in enumerate(zip(global_model_test_accuracy, global_model_test_loss)):
        max_acc = max(max_acc, acc)
        print(f"Round: [{i}]  Acc: {acc:.4f}   Max Acc: {max_acc:.4f}   Loss: {loss:.4f}")

    acc_list_l, acc_list_g, loss_list = local_clients_test_accuracy(args, global_protos)

    print('For all users (with protos), mean of test acc is {:.5f}, std of test acc is {:.5f}'.format(
        np.mean(acc_list_g), np.std(acc_list_g)))
    print('For all users (w/o protos), mean of test acc is {:.5f}, std of test acc is {:.5f}'.format(
        np.mean(acc_list_l), np.std(acc_list_l)))

    print("Round | Accuracy | Max Acc (till now) | Loss")
    print("----------------------------------------------")
    max_acc_so_far = 0.0
    for i, (acc, loss) in enumerate(zip(clients_test_acc, clients_test_loss)):
        max_acc_so_far = max(max_acc_so_far, acc)
        print(f"{i:5d} | {acc:.4f}   | {max_acc_so_far:.4f}            | {loss:.4f}")

if __name__ == '__main__':
    start_time = time.time()

    args = args_parser()
    current_path = os.path.dirname(os.path.abspath(__file__))
    print(f'current_path: {current_path}')
    root_path = os.path.dirname(current_path)
    print(f'root_path: {root_path}')
    date = datetime.now()
    
    current_date_hour = date.strftime('%Y_%m_%d_%H_%M_%S')
    random_number = random.randint(1, 1000)

    root_path = "FedProtoKD"

    args.models_save = os.path.join(root_path, 'data','models_save', f'FedProtoKD_{args.dataset}_{current_date_hour}_{random_number}')

    os.makedirs(args.models_save, exist_ok=True)
    print(f'args.models_save: {args.models_save}')

    args.client_dataset_save_path = os.path.join(root_path, 'data', 'dataset_splits', f'{args.dataset}_{args.alpha}_{args.data_pathological}_{args.ways}_usr{args.num_users}_{args.public_subset_size}')
    os.makedirs(args.client_dataset_save_path, exist_ok=True)
    print(f'args.client_dataset_save_path: {args.client_dataset_save_path}')
    args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f'args.device: {args.device}')

    for arg, value in vars(args).items():
        print(f"{arg:20} : {value}")

    args.device = torch.device(args.device)
    if args.device == 'cuda':
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed(args.seed)
        torch.manual_seed(args.seed)
    else:
        torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # split dataset among user and save to directory
    if not os.listdir(args.client_dataset_save_path):
        train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset = get_dataset(args)
        save_data(args, train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset)
        del train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset
        torch.cuda.empty_cache()
        
    else:
        print(f"The directory {args.client_dataset_save_path} is not empty.")

    local_model_list, model_choices = {}, []
    if args.local_learnable_layer:
        model_choices = [resnet18Learnable, resnet50Learnable, resnet34Learnable, resnet101Learnable, mobilenet_v2, googlenet]
        # model_choices = [resnet18Learnable, resnet50Learnable, resnet34Learnable, resnet101Learnable]
        if args.IsHomogeneousModel:
            model_choices = [resnet34Learnable]
        model_dict = {
            'resnet18Learnable': 'resnet18',
            'resnet50Learnable': 'resnet50',
            'resnet34Learnable': 'resnet34',
            'resnet101Learnable': 'resnet101',
            'mobilenet_v2': 'mobilenet_v2',
            'googlenet': 'googlenet'
        }
    else:
        model_choices = [resnet18, resnet50, resnet34, resnet101]
    model_type_mapping = {}

    num_repeats = (args.num_users // len(model_choices)) + 1
    balanced_list = (model_choices * num_repeats)[:args.num_users]
    # Shuffle it so the order is random, but the counts are balanced
    random.shuffle(balanced_list)

    for idx, model_fn in enumerate(balanced_list):
        model_name = model_fn.__name__ 
        print(f'{idx}: {model_name}')
        if args.local_learnable_layer:
            model_type_mapping[str(idx)] = model_dict[model_name]
        else:
            model_type_mapping[str(idx)] = model_name
        
        if model_fn == mobilenet_v2:
            local_model = mobilenet_v2(args.proto_comn_dim, pretrained=False, num_classes=args.num_classes)
        elif model_fn == googlenet:
            local_model = googlenet(args.proto_comn_dim, num_classes=args.num_classes, aux_logits=False)
        else:
            local_model = model_fn(args, pretrained=False, num_classes=args.num_classes)
            
        if args.IsPretrained:
            print(f'args.IsPretrained: {args.IsPretrained}')
            initial_weight = model_zoo.load_url(model_urls[model_name])
            initial_weight_1 = local_model.state_dict()
            for key in initial_weight.keys():
                if key.startswith('fc.') or key.startswith('conv1') or key.startswith('bn1') or key.startswith('projection'):
                    initial_weight[key] = initial_weight_1[key]
            local_model.load_state_dict(initial_weight, strict=False)
        
        local_model.to(args.device)
        save_item(local_model, "client", f'model_{idx}', args.models_save)
        del local_model
        torch.cuda.empty_cache()
        

    save_model_type_mapping(args.models_save, model_type_mapping)

    global_model = resnet34Learnable(args, pretrained=False, num_classes=args.num_classes)
    save_item(global_model, "server", f'model', args.models_save)
    del global_model
    torch.cuda.empty_cache()
    gc.collect()

    FedProto_modelheter(args)

