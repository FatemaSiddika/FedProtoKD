import copy
import torch
from torchvision import datasets, transforms
from lib.sampling import *
import numpy as np
from torch.utils.data import Subset
from torch.utils.data import Dataset
import pickle
import os
import torch.nn.functional as F
from collections import Counter
from torch.autograd import Variable
import json
from torchvision import transforms, datasets
import math
import random
import shutil
import gc
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class AddGaussianNoise(object):
    def __init__(self, mean=0., std=1., net_id=None, total=0):
        self.std = std
        self.mean = mean
        self.net_id = net_id
        self.num = int(sqrt(total))
        if self.num * self.num < total:
            self.num = self.num + 1

    def __call__(self, tensor):
        if self.net_id is None:
            return tensor + torch.randn(tensor.size()) * self.std + self.mean
        else:
            tmp = torch.randn(tensor.size())
            filt = torch.zeros(tensor.size())
            size = int(28 / self.num)
            row = int(self.net_id / size)
            col = self.net_id % size
            for i in range(size):
                for j in range(size):
                    filt[:, row * size + i, col * size + j] = 1
            tmp = tmp * filt
            return tensor + tmp * self.std + self.mean

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


class SubsetWithTargets(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
        self.targets = np.array(self.dataset.targets)[indices]

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

    def __len__(self):
        return len(self.indices)
    

trans_cifar10_train = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                               std=[0.229, 0.224, 0.225])])

trans_cifar10_val = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                             std=[0.229, 0.224, 0.225])])

trans_cifar100_train = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                                               std=[0.267, 0.256, 0.276])])
trans_cifar100_val = transforms.Compose([transforms.ToTensor(),
                                         transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                                              std=[0.267, 0.256, 0.276])])

def pad_reflect(x):
    return F.pad(Variable(x.unsqueeze(0), requires_grad=False), (4, 4, 4, 4), mode='reflect').data.squeeze()



def assign_classes_to_users(num_users, num_classes, ways):
    # Create a list with sufficient occurrences of each class
    repetitions = math.ceil((ways * num_users) / num_classes)
    class_pool = list(range(num_classes)) * repetitions

    # Shuffle the class pool to randomize
    random.shuffle(class_pool)

    # Assign classes to users ensuring uniqueness
    classes_per_user = []
    class_index = 0  # To track our position in the class pool
    
    for i in range(num_users):
        assigned_classes = set()
        
        # Keep selecting classes until we have `ways` unique ones
        while len(assigned_classes) < ways:
            assigned_classes.add(class_pool[class_index])
            class_index += 1
            
            # If we run out of the class pool, reshuffle the remaining pool
            if class_index >= len(class_pool):
                remaining_classes = [cls for cls in range(num_classes) if cls not in assigned_classes]
                random.shuffle(remaining_classes)
                class_pool = remaining_classes + class_pool[class_index:]
                class_index = 0

        classes_per_user.append(list(assigned_classes))

    # Validate distribution
    class_counts = {i: 0 for i in range(num_classes)}
    for user_classes in classes_per_user:
        for cls in user_classes:
            class_counts[cls] += 1

    return classes_per_user, class_counts

def organize_val_set(val_dir, annotations_file):
    """
    Moves validation images in TinyImageNet from a flat list to subfolders 
    based on their class labels, making it compatible with ImageFolder.
    """
    val_img_dir = os.path.join(val_dir, 'images')
    
    # Check if already organized (if images folder is empty or doesn't exist)
    if not os.path.exists(val_img_dir):
        return

    # Open the annotations file to map images to classes
    with open(os.path.join(val_dir, annotations_file), 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            img_name = parts[0]
            class_label = parts[1]
            
            # Create class directory if it doesn't exist
            class_dir = os.path.join(val_dir, class_label)
            if not os.path.exists(class_dir):
                os.makedirs(class_dir)
            
            # Move the image
            src_path = os.path.join(val_img_dir, img_name)
            dst_path = os.path.join(class_dir, img_name)
            
            if os.path.exists(src_path):
                os.rename(src_path, dst_path)
    
    # Remove the empty 'images' directory
    if os.path.exists(val_img_dir) and not os.listdir(val_img_dir):
        os.rmdir(val_img_dir)

def get_dataset(args):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """
    public_dataset = None
    current_path = os.path.dirname(os.path.abspath(__file__))
    root_path = os.path.dirname(current_path)
    data_dir = os.path.join(root_path, 'data', args.dataset)
    args.data_dir = data_dir
    print(f'args.data_dir: {args.data_dir}')
    user_groups_lt = {}
    classes_list= None
    classes_list_gt = None
    n_list = None
    class_counts = None

    if args.data_pathological:
        n_list, class_counts = assign_classes_to_users(args.num_users, args.num_classes, args.ways)
    
        # Print class assignments
        for i, classes in enumerate(n_list):
            print(f"User {i + 1}: Classes {classes}")
        print(class_counts)
    
    
    if args.dataset == 'cifar10':

        # Refactored transform without Lambda
        transform_train = transforms.Compose([
            transforms.Pad(4, padding_mode='reflect'),  # Padding with reflection
            transforms.RandomCrop(32),                 # Randomly crop back to 32x32
            transforms.RandomHorizontalFlip(),         # Randomly flip horizontally
            transforms.ToTensor(),                     # Convert to Tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])  # Normalize
        ])

        train_dataset_full = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=trans_cifar10_val)

        public_indices = []
        train_indices = []
        num_classes = 10
        samples_per_class = int(args.public_subset_size / num_classes)
        
        labels = np.array(train_dataset_full.targets)
        for class_idx in range(num_classes):
            class_indices = np.where(labels == class_idx)[0]
            np.random.seed(42)
            selected_public_indices = np.random.choice(class_indices, samples_per_class, replace=False)
            public_indices.extend(selected_public_indices)
            remaining_indices = list(set(class_indices) - set(selected_public_indices))
            train_indices.extend(remaining_indices)

        train_dataset = SubsetWithTargets(train_dataset_full, train_indices)
        public_dataset = SubsetWithTargets(train_dataset_full, public_indices)

        print(f"Train Dataset: {len(train_dataset)} images")
        print(f"Public Dataset: {len(public_dataset)} images")
        print(f"Test Dataset: {len(test_dataset)} images")

        public_labels = [train_dataset_full.targets[idx] for idx in public_indices]
        class_distribution = Counter(public_labels)
        for class_idx, count in sorted(class_distribution.items()):
            print(f"Class {class_idx}: {count} samples")
        
        if args.iid:
            user_groups = cifar_iid(train_dataset, args.num_users)
            user_groups_lt = cifar_iid(test_dataset, args.num_users)

        elif args.data_pathological:
            user_groups, classes_list, classes_list_gt = cifar10_noniid(args, train_dataset, args.num_users, n_list)
            user_groups_lt = cifar10_noniid_lt(args, test_dataset, args.num_users, classes_list)

        elif args.alpha > 0.0:
            user_groups, classes_list, classes_list_gt, proportions_list = cifar10_noniid_Dirichlet(args, train_dataset, args.num_users, args.alpha)
            user_groups_lt = cifar10_noniid_Dirichlet_lt(args, test_dataset, args.num_users, proportions_list)

    elif args.dataset == 'cifar100':

        transform_train = transforms.Compose([
                transforms.Pad(4, padding_mode='reflect'),
                transforms.RandomCrop(32),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
            ])
        train_dataset_full = datasets.CIFAR100(data_dir, train=True, download=True, transform=transform_train)
        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True, transform=trans_cifar100_val)

        public_indices = []
        train_indices = []

        num_classes = 100
        samples_per_class = int(args.public_subset_size / num_classes)

        labels = np.array(train_dataset_full.targets)

        for class_idx in range(num_classes):
            class_indices = np.where(labels == class_idx)[0]
            np.random.seed(42)
            selected_public_indices = np.random.choice(class_indices, samples_per_class, replace=False)
            public_indices.extend(selected_public_indices)
            remaining_indices = list(set(class_indices) - set(selected_public_indices))
            train_indices.extend(remaining_indices)

        train_dataset = Subset(train_dataset_full, train_indices)
        public_dataset = Subset(train_dataset_full, public_indices)

        # Shuffling the dataset
        num_samples = len(public_dataset)
        shuffled_indices = torch.randperm(num_samples).tolist()
        public_dataset = Subset(public_dataset, shuffled_indices)

        # Extract the labels for public and test datasets
        public_labels = labels[public_indices]
        train_labels = labels[train_indices]

        print(f"Train Dataset: {len(train_dataset)} images")
        print(f"Public Dataset: {len(public_dataset)} images")
        print(  f"Test Dataset: {len(test_dataset)} images")

        if args.iid:
            user_groups = cifar_iid(train_dataset, args.num_users)
        elif args.alpha > 0.0:
            user_groups, classes_list, classes_list_gt, proportions_list = cifar100_noniid_Dirichlet(args, train_dataset, train_labels, args.num_users, args.alpha)
            user_groups_lt = cifar100_noniid_Dirichlet_lt(args, test_dataset, args.num_users, proportions_list)
        else:
            user_groups, classes_list, classes_list_gt = cifar100_noniid(args, train_dataset, args.num_users, args.k)
            user_groups_lt = cifar100_noniid_lt(args, test_dataset, args.num_users, classes_list)

    elif args.dataset == 'tinyimagenet':
        
        transform_train = transforms.Compose([
            transforms.Resize(32),                     
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                std=[0.229, 0.224, 0.225])
        ])

        train_dataset_full = datasets.ImageFolder(root=data_dir + "/train", transform=transform_train)
        test_dataset = datasets.ImageFolder(root=data_dir + "/val", transform=transform_train)
        
        print(f'test_dataset loaded from: {data_dir}/val')
        
        public_indices = []
        train_indices = []
        num_classes = 200  
        samples_per_class = 50  

        labels = np.array([label for _, label in train_dataset_full])
        # Splitting the dataset into train and public subsets
        for class_idx in range(num_classes):
            class_indices = np.where(labels == class_idx)[0]
            np.random.seed(42)
            selected_public_indices = np.random.choice(class_indices, samples_per_class, replace=False)
            public_indices.extend(selected_public_indices)
            remaining_indices = list(set(class_indices) - set(selected_public_indices))
            train_indices.extend(remaining_indices)

        train_dataset = Subset(train_dataset_full, train_indices)
        public_dataset = Subset(train_dataset_full, public_indices)

        print(f"Train Dataset: {len(train_dataset)} images")
        print(f"Public Dataset: {len(public_dataset)} images")
        print(f"Test Dataset: {len(test_dataset)} images")

        public_labels = [train_dataset_full.samples[idx][1] for idx in public_indices]
        class_distribution = Counter(public_labels)
        public_labels = labels[public_indices]  
        train_labels = labels[train_indices]     

        if args.iid:
            user_groups = tinyimagenet_iid(train_dataset, args.num_users)
            user_groups_lt = tinyimagenet_iid(test_dataset, args.num_users)

        elif args.data_pathological:
            user_groups, classes_list, classes_list_gt = tinyimagenet_noniid(args, train_dataset, train_labels, args.num_users, n_list)
            user_groups_lt = tinyimagenet_noniid_lt(args, test_dataset, args.num_users, classes_list)

        elif args.alpha > 0.0:
            user_groups, classes_list, classes_list_gt, proportions_list = tinyimagenet_noniid_Dirichlet(args, train_dataset, train_labels, args.num_users, args.alpha)
            user_groups_lt = tinyimagenet_noniid_Dirichlet_lt(args, test_dataset, args.num_users, proportions_list)

    return train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset

def load_public_dataset(load_dir):
    dataset_path = os.path.join(load_dir, 'public_dataset.pth')

    if os.path.exists(dataset_path):
        # weights_only=False allows loading custom classes like your dataset
        dataset = torch.load(dataset_path, weights_only=False)
        return dataset
    else:
        return None    

def load_test_dataset(load_dir):
    dataset_path = os.path.join(load_dir, 'test_dataset.pth')

    if os.path.exists(dataset_path):
        dataset = torch.load(dataset_path, weights_only=False)
        return dataset
    else:
        return None     


def average_weights_utill(w):

    if not w or len(w) == 0:
        raise ValueError("The list of weights cannot be empty.")
    
    # Initialize the averaged weights with a deep copy of the first model's weights
    w_avg = copy.deepcopy(w[0])
    
    # Iterate over each key in the state dictionary
    for key in w_avg.keys():
        # Start with the first model's weights for this key
        # Then add the corresponding weights from the other models
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        # Divide by the number of models to compute the average
        w_avg[key] = torch.div(w_avg[key], len(w))
    
    return w_avg


def average_weights_sem(w, n_list):
    k = 2
    model_dict = {}
    for i in range(k):
        model_dict[i] = []

    idx = 0
    for i in n_list:
        if i< np.mean(n_list):
            model_dict[0].append(idx)
        else:
            model_dict[1].append(idx)
        idx += 1

    ww = copy.deepcopy(w)
    for cluster_id in model_dict.keys():
        model_id_list = model_dict[cluster_id]
        w_avg = copy.deepcopy(w[model_id_list[0]])
        for key in w_avg.keys():
            for j in range(1, len(model_id_list)):
                w_avg[key] += w[model_id_list[j]][key]
            w_avg[key] = torch.true_divide(w_avg[key], len(model_id_list))
        for model_id in model_id_list:
            for key in ww[model_id].keys():
                ww[model_id][key] = w_avg[key]

    return ww

def average_weights_per(w):
    w_avg = copy.deepcopy(w)
    for key in w[0].keys():
        if key[0:2] != 'fc':
            for i in range(1, len(w)):
                w_avg[0][key] += w[i][key]
            w_avg[0][key] = torch.true_divide(w_avg[0][key], len(w))
            for i in range(1, len(w)):
                w_avg[i][key] = w_avg[0][key]
    return w_avg

def average_weights_het(w):
    w_avg = copy.deepcopy(w)
    for key in w[0].keys():
        if key[0:4] != 'fc2.':
            for i in range(1, len(w)):
                w_avg[0][key] += w[i][key]
            w_avg[0][key] = torch.div(w_avg[0][key], len(w))
            for i in range(1, len(w)):
                w_avg[i][key] = w_avg[0][key]
    return w_avg


def aggregate_fedavg(nets_params, local_datasize, global_model_param):

    total_data_points = sum(local_datasize)
    fed_avg_freqs = [size/ total_data_points for size in local_datasize]
        
    for idx, net_para in enumerate(nets_params):
        if idx == 0:
            for key in net_para:
                global_model_param[key] = net_para[key] * fed_avg_freqs[idx]
        else:
            for key in net_para:
                global_model_param[key] += net_para[key] * fed_avg_freqs[idx]

    return global_model_param

def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model                 : {args.model}')
    print(f'    Optimizer             : {args.optimizer}')
    print(f'    dataset               : {args.dataset}')
    print(f'    Learning              : {args.lr}')
    print(f'    G Rounds              : {args.rounds}')
    print(f'    num_users             : {args.num_users}')
    print(f'    num_classes           : {args.num_classes}')

    print(f'    iid:                  : {args.iid}')
    print(f'    Non-IID alpha         : {args.alpha}')
    print(f'    Fraction of users     : {args.frac}')
    print(f'    Local Batch size      : {args.local_bs}')
    print(f'    Global Batch size     : {args.global_bs}')
    print(f'    Local Training Epochs : {args.local_train_ep}')
    print(f'    Server Model Epochs   : {args.global_epochs}')
    print(f'    Local update Epochs   : {args.local_trn_g_data}')
    print(f'    only_logits_loss      : {args.only_logits_loss}')
    print(f'    loss_adjust_and_kdhtfl     : {args.loss_adjust_and_kdhtfl}')
    print(f'    is_apply_ce_adjust_weight  : {args.is_apply_ce_adjust_weight}')
    print(f'    adaptive_margin            : {args.adaptive_margin}')
    print(f'    apply_local_regularization : {args.apply_local_regularization}')
    print(f'    IsLogitsApply:             : {args.IsLogitsApply}')
    print(f'    RankAlpha:                 : {args.RankAlpha}')
    print(f'    epsilon:                   : {args.epsilon}')
    print(f'    gamma:                     : {args.gamma}')
    print(f'    delta_max:                 : {args.delta_max}')
    print(f'    big0:                      : {args.big0}')
    print(f'    theta:                     : {args.theta}')
    print(f'    lambda_reg:                : {args.lambda_reg}')
    print(f'    margin:                    : {args.margin}')
    print(f'    IsPretrained:              : {args.IsPretrained}')
    print(f'    local_learnable_layer:     : {args.local_learnable_layer}')
    print(f'    proto_comn_dim:            : {args.proto_comn_dim}')
    print(f'    compute_hard_contra_loss:  : {args.compute_hard_contrastive_loss}')
    print(f'    class_wise_margin:         : {args.class_wise_margin}')
    print(f'    sample_filter_ablation:    : {args.sample_filter_ablation}')
    print(f'    data_pathological:         : {args.data_pathological}')
    print(f'    FedTGP:                    : {args.FedTGP}')
    print(f'    ACTGP_epoch:               : {args.ACTGP_epoch}')

    return

class PublicDataLoader:
    def __init__(self, public_dataset, subset_size):
        self.public_dataset = public_dataset
        self.subset_size = subset_size
        self.current_index = 0

    def get_next_subset(self):
        if self.current_index >= len(self.public_dataset):
            self.current_index = 0

        next_index = self.current_index + self.subset_size
        if next_index > len(self.public_dataset):
            next_index = len(self.public_dataset)

        indices = list(range(self.current_index, next_index))
        self.current_index = next_index

        subset = torch.utils.data.Subset(self.public_dataset, indices)
        return subset


def save_dict(data, filename):
    with open(filename, 'wb') as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def save_item(item, role, item_name, item_path=None):
    if not os.path.exists(item_path):
        os.makedirs(item_path)
    torch.save(item, os.path.join(item_path, role + "_" + item_name + ".pt"))
    

def load_item(role, item_name, item_path=None):
    try:
        # return torch.load(os.path.join(item_path, role + "_" + item_name + ".pt"))
        return torch.load(os.path.join(item_path, role + "_" + item_name + ".pt"), weights_only=False)
    except FileNotFoundError:
        print(os.path.join(item_path, role + "_" + item_name + ".pt"))
        print(role, item_name, 'Not Found')
        return None

def save_model_type_mapping(model_dir, model_type_mapping):
    """ Save the model type mapping for each client. """
    mapping_path = os.path.join(model_dir, 'model_type_mapping.json')
    with open(mapping_path, 'w') as f:
        json.dump(model_type_mapping, f)

def load_model_type_mapping(model_dir):
    """Load the model type mapping for each client if it exists."""
    mapping_path = os.path.join(model_dir, 'model_type_mapping.json')
    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            return json.load(f)
    return None


def save_model_rank_mapping(model_dir, model_type_mapping):
    mapping_path = os.path.join(model_dir, 'model_rank_mapping.json')
    with open(mapping_path, 'w') as f:
        json.dump(model_type_mapping, f)

def load_model_rank_mapping(model_dir):
    mapping_path = os.path.join(model_dir, 'model_rank_mapping.json')
    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            return json.load(f)
    return None


def load_individual_client_dataset(load_dir, user_idx, data_type):
    
    if data_type == "train":
        dataset_path = os.path.join(load_dir, f'user_{user_idx}_train_dataset.pth')
    elif data_type == "test":
        dataset_path = os.path.join(load_dir, f'user_{user_idx}_test_dataset.pth')
    else:
        return None

    if os.path.exists(dataset_path):
        client_dataset= torch.load(dataset_path, weights_only=False)
        return client_dataset
    else:
        print(f'return none')
        return None
    

def agg_func_FedProto(protos):
    for [label, proto_list] in protos.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            protos[label] = proto / len(proto_list)
        else:
            protos[label] = proto_list[0]
    return protos

def proto_aggregation_FedProto(local_protos_list):
    agg_protos_label = dict()
    for idx in local_protos_list:
        local_protos = local_protos_list[idx]
        for label in local_protos.keys():
            if label in agg_protos_label:
                agg_protos_label[label].append(local_protos[label])
            else:
                agg_protos_label[label] = [local_protos[label]]

    for [label, proto_list] in agg_protos_label.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            agg_protos_label[label] = [proto / len(proto_list)]
        else:
            agg_protos_label[label] = [proto_list[0].data]

    return agg_protos_label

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


def global_protos_max_min_gap_FedProto(args, global_protos):
    min_gap = None
    max_gap = None
    gap = torch.ones(args.num_classes, device=args.device) * 1e9
    for k1 in global_protos.keys():
        for k2 in global_protos.keys():
            if k1 > k2:
                # Extract the tensor from the list and ensure it’s on the correct device
                proto1 = global_protos[k1][0].to(device=args.device, dtype=torch.float32)
                proto2 = global_protos[k2][0].to(device=args.device, dtype=torch.float32)
                dis = torch.norm(proto1 - proto2, p=2)
                gap[k1] = torch.min(gap[k1], dis)
                gap[k2] = torch.min(gap[k2], dis)
                
    min_gap = torch.min(gap)
    for i in range(len(gap)):
        if gap[i] > torch.tensor(1e8, device=args.device):
            gap[i] = min_gap
    max_gap = torch.max(gap)
    return min_gap, max_gap, gap


def global_protos_max_min_gap_FedProto(args, global_protos):
    gap = torch.ones(args.num_classes, device=args.device) * 1e9

    for k1 in global_protos.keys():
        for k2 in global_protos.keys():
            if k1 > k2:
                # Convert nested lists to tensors
                proto1 = torch.tensor(global_protos[k1], device=args.device, dtype=torch.float32)
                proto2 = torch.tensor(global_protos[k2], device=args.device, dtype=torch.float32)

                # Ensure tensors are 1D (flattened) for norm calculation
                proto1 = proto1.view(-1)
                proto2 = proto2.view(-1)

                # Calculate the L2 distance between prototypes
                dis = torch.norm(proto1 - proto2, p=2)

                # Update min gap for the corresponding classes
                gap[k1] = torch.min(gap[k1], dis)
                gap[k2] = torch.min(gap[k2], dis)

    # Calculate min and max gap
    min_gap = torch.min(gap)
    for i in range(len(gap)):
        if gap[i] > 1e8:
            gap[i] = min_gap
    max_gap = torch.max(gap)

    return min_gap.item(), max_gap.item(), gap


def sigmoid_scaling(normalized_distance, central_point, increase_factor=1.1):
    return increase_factor * (1 - 1 / (1 + torch.exp(-10 * (normalized_distance - central_point))))  # Sigmoid scaling

def load_local_model_name_dim(model_dir, idx):
    model_type_mapping = load_model_type_mapping(model_dir)
    model_name = model_type_mapping[str(idx)]
    
    if model_name == "resnet18" or model_name == "resnet34":
        feature_dim = 512
    elif model_name == "resnet50" or model_name == "resnet101" or model_name == "resnet152":
        feature_dim = 2048
    elif model_name == "mobilenet_v2":
        feature_dim = 1280
    elif model_name == "googlenet":
        feature_dim = 1280
    else:
        raise ValueError(f"Unsupported model type: {model_name}")
    
    return model_name, feature_dim


def load_train_dataset(load_dir):
    dataset_path = os.path.join(load_dir, 'train_dataset.pth')

    if os.path.exists(dataset_path):
        dataset = torch.load(dataset_path, weights_only=False)
        return dataset
    else:
        return None

def load_class_list_pkl_file(load_dir):
    pkl_file_path = os.path.join(load_dir, 'classes_list_gt.pkl')
    with open(pkl_file_path, 'rb') as f:
        classes_list_gt = pickle.load(f)  
        return classes_list_gt

def load_pkl_file(load_dir, file_name):
    pkl_file_path = os.path.join(load_dir, f'{file_name}.pkl')
    with open(pkl_file_path, 'rb') as f:
        load_data_pkl = pickle.load(f)  
        return load_data_pkl
 
def save_data(args, train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt, public_dataset):
    save_dir = args.client_dataset_save_path

    print(os.path.join(save_dir, 'train_dataset.pth'))

    if train_dataset is None:
        print(f'train_dataset is None')

    torch.save(train_dataset, os.path.join(save_dir, 'train_dataset.pth'))
    torch.save(test_dataset, os.path.join(save_dir, 'test_dataset.pth'))
    torch.save(public_dataset, os.path.join(save_dir, 'public_dataset.pth'))

    # Save user group data and classes lists
    with open(os.path.join(save_dir, 'user_groups.pkl'), 'wb') as f:
        pickle.dump(user_groups, f)
    with open(os.path.join(save_dir, 'user_groups_lt.pkl'), 'wb') as f:
        pickle.dump(user_groups_lt, f)
    with open(os.path.join(save_dir, 'classes_list.pkl'), 'wb') as f:
        pickle.dump(classes_list, f)
    with open(os.path.join(save_dir, 'classes_list_gt.pkl'), 'wb') as f:
        pickle.dump(classes_list_gt, f)

    # Save individual client data
    for user_idx in range(args.num_users):
        user_train_indices = user_groups[user_idx]
        user_test_indices = user_groups_lt[user_idx]

        user_train_dataset = torch.utils.data.Subset(train_dataset, user_train_indices)
        user_test_dataset = torch.utils.data.Subset(test_dataset, user_test_indices)

        torch.save(user_train_dataset, os.path.join(save_dir, f'user_{user_idx}_train_dataset.pth'))
        torch.save(user_test_dataset, os.path.join(save_dir, f'user_{user_idx}_test_dataset.pth'))

def get_lr_and_weight_decay(model, dataset):
    lr_dict = {
        'cifar10': {
            'resnet18': 0.001,
            'resnet34': 0.001,
            'resnet50': 0.0005,
            'resnet101': 0.0005,
            'resnet152': 0.0003,
            'mobilenet_v2': 0.001,
            'googlenet': 0.001,
        },
        'cifar100': {
            'resnet18': 0.001,
            'resnet34': 0.001,
            'resnet50': 0.0005,
            'resnet101': 0.0005,
            'resnet152': 0.0003,
            'mobilenet_v2': 0.001,
            'googlenet': 0.001,
        },
    'tinyimagenet': {
        'resnet18': 0.001,
        'resnet34': 0.0005,
        'resnet50': 0.0005,
        'resnet101': 0.0005,
        'resnet152': 0.001,
        'mobilenet_v2': 0.0005,
        'googlenet': 0.0005,
    }
    }

    # Recommended weight decays for different datasets and models
    wd_dict = {
        'cifar10': {
            'resnet18': 1e-4,
            'resnet34': 1e-4,
            'resnet50': 1e-4,
            'resnet101': 1e-4,
            'resnet152': 1e-4,
            'mobilenet_v2': 4e-5,  # Typical for MobileNet
            'googlenet': 1e-4,
        },
        'cifar100': {
            'resnet18': 1e-4,
            'resnet34': 1e-4,
            'resnet50': 1e-4,
            'resnet101': 1e-4,
            'resnet152': 1e-4,
            'mobilenet_v2': 4e-5,  # Typical for MobileNet
            'googlenet': 1e-4,
        },
    'tinyimagenet': {
        'resnet18': 0.0001,      # Revert to stable value
        'resnet34': 0.0001,      # Revert to stable value
        'resnet50': 0.0001,      # Revert to stable value
        'resnet101': 0.0001,     # Revert to stable value
        'resnet152': 0.0001,     # Revert to stable value
        'mobilenet_v2': 4e-5,  # Revert (MobileNets need low WD)
        'googlenet': 1e-4,     # Revert to stable value
    },
    }

    # Return the learning rate and weight decay for the model and dataset
    return {
        'learning_rate': lr_dict.get(dataset, {}).get(model, None),
        'weight_decay': wd_dict.get(dataset, {}).get(model, None),
    }


def retrieve_lr_wd_from_log(model_log, dataset):
    lr_wd_log = {}
    
    for idx, model_name in model_log.items():
        # Convert model name to lowercase to match the convention (e.g., 'resnet18' instead of 'resnet18FedAvg')
        model_base_name = model_name.replace("FedAvg", "").lower()
        print(f'model_base_name: {model_base_name}')
        try:
            # Get the learning rate and weight decay using the earlier function
            lr_wd = get_lr_and_weight_decay(model_base_name, dataset)
            lr_wd_log[idx] = lr_wd
            print(f'idx{idx}: {lr_wd}')
        except ValueError as e:
            print(f"Error: {e} for model {model_name} at idx {idx}")
    
    return lr_wd_log


def average_weights_vanilla(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg


def average_weights_vanilla_sample_count(w, local_datasize):
    
    # Error handling
    if not w or not local_datasize:
        raise ValueError("w and local_datasize must be non-empty")
    if len(w) != len(local_datasize):
        raise ValueError("Length of w and local_datasize must match")
    
    total_data_points = sum(local_datasize)
    if total_data_points == 0:
        raise ValueError("Total data points cannot be zero")
    
    # Compute weights based on sample counts
    fed_avg_freqs = [size / total_data_points for size in local_datasize]
    
    # Initialize with first client's weights
    w_avg = copy.deepcopy(w[0])
    
    # Weighted averaging
    for key in w_avg.keys():
        # Start with first client's weighted contribution
        w_avg[key] = w_avg[key] * fed_avg_freqs[0]
        # Add remaining clients' weighted contributions
        for i in range(1, len(w)):
            w_avg[key] += w[i][key] * fed_avg_freqs[i]
    
    return w_avg


sns.set_theme(style="white", font_scale=1.8) 

plt.rcParams.update({
    'font.size': 24,           # General Text
    'axes.labelsize': 28,      # X and Y Labels
    'axes.titlesize': 30,      # Title
    'xtick.labelsize': 30,     # X Ticks
    'ytick.labelsize': 30,     # Y Ticks
    'legend.fontsize': 28,     # Legend
    'figure.figsize': (16, 12) # Slightly taller figure
})

def sigmoid_scaling(x, center, increase_factor=1.05):
    k = 10 
    return 1 / (1 + torch.exp(-k * (x - center))) * increase_factor

def maximize_and_adaptively_reduce_loss(args, selected_distance):

    gamma = args.big0

    total_samples = len(selected_distance)
    num_positive = int(total_samples * gamma)

    # Extract the distances from the filtered data
    distances = np.array(selected_distance)

    # Compute inverse of distances (1/distance) for giving higher importance to smaller distances
    inverse_distances = 1 / (distances + 1e-8)  # Add epsilon to avoid division by zero

    # Normalize the inverse distances between 0 and 1
    min_inv_distance, max_inv_distance = inverse_distances.min(), inverse_distances.max()
    normalized_inverse_distances = (inverse_distances - min_inv_distance) / (max_inv_distance - min_inv_distance)

    # Use the median of the normalized distances as the central point for sigmoid scaling
    central_point = np.median(normalized_inverse_distances)

    # Initialize tensor for storing adjustment factors
    factors_tensor = torch.zeros(total_samples)

    for idx, distance in enumerate(selected_distance):
        normalized_distance = normalized_inverse_distances[idx]
        if idx < num_positive:
            # Maximize loss for the top 70% (closer distances): Apply inverse normalized distance
            factor = 1 + 2 * normalized_distance  # Increase the importance of smaller distances
            factors_tensor[idx] = factor  # Assign to tensor
        else:
            # For the last 30%, use a smooth sigmoid-based reduction factor centered on the median
            factor = sigmoid_scaling(torch.tensor(normalized_distance), central_point, increase_factor=1.05)  # Less aggressive reduction
            factors_tensor[idx] = factor  # Assign to tensor

    try:
        current_round = args.curr_g_round
    except AttributeError:
        current_round = "unknown"

    return factors_tensor

def plot_prototype_distance_distribution(filtered_data, save_path):
    """
    Visualizes L2 distance, coloring samples based on whether they are 
    below or above the global mean distance.
    """
    print(f"Generating Plot: Prototype Distance Distribution (Mean-Based) -> {save_path}")
    
    # 1. Unpack Data
    distances = np.array([float(x[1]) for x in filtered_data])
    labels = [int(x[3]) for x in filtered_data]
    
    # --- Calculate Mean Threshold ---
    mean_distance = np.mean(distances)

    # 2. Assign Categories based on Mean Threshold
    categories = []
    for d in distances:
        if d <= mean_distance:
            categories.append('Below Mean')
        else:
            categories.append('Above Mean')

    df = pd.DataFrame({
        'Pseudo-Class': labels,
        'L2 Distance': distances,
        'Quality': categories
    })

    plt.figure(figsize=(16, 8))
    
    # Palette: Green for Good (<= Mean), Red for Bad (> Mean)
    custom_palette = {
        'Below Mean': '#2ecc71', # Green
        'Above Mean': '#e74c3c'   # Red
    }

    ax = sns.stripplot(
        data=df, 
        x='Pseudo-Class', 
        y='L2 Distance',
        hue='Quality', 
        palette=custom_palette, 
        jitter=0.25, 
        alpha=0.9, 
        s=15,
        zorder=1 
    )
    
    sns.pointplot(
        data=df, 
        x='Pseudo-Class', 
        y='L2 Distance', 
        estimator=np.mean, 
        color='blue', 
        markers='D', 
        join=False, 
        scale=1.5, 
        label='Class Mean Distance'
    )

    plt.xlabel("Pseudo-Label Class ID", fontsize=26)
    plt.ylabel("L2 Distance (Lower = Higher Quality)", fontsize=25)

    # Increase Tick Label Fonts (x-trix and y-trix)
    ax.tick_params(axis='both', which='major', labelsize=26)
    
    # Improve Legend
    plt.legend(loc='upper right', framealpha=0.95, facecolor='white', fontsize=24)

    plt.grid(False)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_adaptive_weighting_logic(selected_distance, assigned_weights, args_gamma, save_path):
    """
    Visualizes weighting curve with clear separation of the 80/20 zones.
    """
    print(f"Generating Plot: Adaptive Weighting Function -> {save_path}")
    
    distances = np.array(selected_distance)
    weights = assigned_weights.cpu().numpy() if isinstance(assigned_weights, torch.Tensor) else np.array(assigned_weights)

    # Sort for clean plotting
    sorted_indices = np.argsort(distances)
    distances = distances[sorted_indices]
    weights = weights[sorted_indices]
    
    total_samples = len(distances)
    num_positive = int(total_samples * args_gamma)
    
    # Define Threshold Distance
    cutoff_dist = distances[num_positive-1] if num_positive < total_samples else distances[-1]

    # Create Classification Labels
    sample_types = []
    for d in distances:
        if d <= cutoff_dist:
            sample_types.append(f'Top {int(args_gamma*100)}% (Boosted)')
        else:
            sample_types.append(f'Bottom {int((1-args_gamma)*100)}% (Reduced)')

    df = pd.DataFrame({
        'L2 Distance': distances,
        'Assigned Weight': weights,
        'Region': sample_types
    })

    plt.figure(figsize=(18, 11))
    
    # Custom Colors to match Plot 1
    custom_palette = {
        f'Top {int(args_gamma*100)}% (Boosted)': '#2ecc71', # Green
        f'Bottom {int((1-args_gamma)*100)}% (Reduced)': '#e74c3c' # Red
    }

    sns.scatterplot(
        data=df,
        x='L2 Distance',
        y='Assigned Weight',
        hue='Region',
        palette=custom_palette,
        s=100, 
        alpha=0.8,
        edgecolor='black'
    )
    
    # Vertical Threshold Line
    plt.axvline(x=cutoff_dist, color='gray', linestyle='--', linewidth=4)

    # Add Text Annotations to explain the "20" line confusion
    # Annotation for Left Side
    mid_left = cutoff_dist / 2
    plt.text(mid_left, max(weights)*0.8, 
             f"{int(args_gamma*100)}% of Data\n(Distance < {cutoff_dist:.1f})", 
             fontsize=22, color='#27ae60', ha='center', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    # Annotation for Right Side
    mid_right = cutoff_dist + (max(distances) - cutoff_dist)/4
    plt.text(mid_right, max(weights)*0.2, 
             f"{int((1-args_gamma)*100)}% of Data\n(Distance > {cutoff_dist:.1f})", 
             fontsize=22, color='#c0392b', ha='left', fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    plt.title("Adaptive Sample Weighting vs. L2 Distance", pad=20, weight='bold')
    plt.xlabel("L2 Distance (X-axis matches Plot 1 Y-axis range)")
    plt.ylabel("Loss Adjustment Factor (Weight)")
    
    plt.legend(loc='upper right', framealpha=0.95, facecolor='white')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()