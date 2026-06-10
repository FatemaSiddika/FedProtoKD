import numpy as np
from torchvision import datasets, transforms
import random
import torch
from collections import defaultdict
from collections import Counter
import torchvision.datasets as datasets
import torchvision.transforms as transforms


def cifar10_noniid(args, dataset, num_users, n_list):
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}  # Initialize user data containers
    labels = np.array(dataset.targets)  # Pre-loaded labels
    
    # Organize the sample indices by class
    indices_per_class = {cls: np.where(labels == cls)[0].tolist() for cls in range(args.num_classes)}
    
    # Print the initial number of samples per class
    print("\nInitial Number of Samples per Class:")
    for cls, indices in indices_per_class.items():
        print(f"Class {cls}: {len(indices)} samples")
    
    # Track total samples assigned to each user and the classes they've received
    class_distributions_per_user = {i: {} for i in range(num_users)}
    
    # Initialize lists for tracking class assignments
    classes_list = []
    classes_list_gt = []
    
    # Distribute samples to users based on their assigned classes in `n_list`
    for cls in range(args.num_classes):
        users_with_class = [i for i, user_classes in enumerate(n_list) if cls in user_classes]
        num_users_with_class = len(users_with_class)
        
        if num_users_with_class > 0:
            # Total samples for this class
            total_samples_for_class = len(indices_per_class[cls])
            print(f"\nDistributing {total_samples_for_class} samples of Class {cls} among {num_users_with_class} users")
            
            # Number of samples each user should get
            samples_per_user = total_samples_for_class // num_users_with_class
            print(f"Each user gets {samples_per_user} samples for Class {cls}")
            
            # Shuffle indices for randomness
            random.shuffle(indices_per_class[cls])
            
            # Distribute the samples evenly to users who need the class
            for i, user_id in enumerate(users_with_class):
                start_idx = i * samples_per_user
                end_idx = start_idx + samples_per_user
                sampled_data = indices_per_class[cls][start_idx:end_idx]
                dict_users[user_id] = np.concatenate((dict_users[user_id], sampled_data), axis=0)
                
                # Print the samples assigned to each user
                print(f"Assigned {len(sampled_data)} samples of Class {cls} to User {user_id + 1}")
                
                # Track sample assignment for class in class_distributions_per_user
                class_distributions_per_user[user_id][cls] = len(sampled_data)
            
            # Handle remaining samples and distribute them round-robin
            remaining_samples = indices_per_class[cls][samples_per_user * num_users_with_class:]
            for i, sample in enumerate(remaining_samples):
                dict_users[users_with_class[i % num_users_with_class]] = np.concatenate(
                    (dict_users[users_with_class[i % num_users_with_class]], [sample]), axis=0
                )
                print(f"Assigned 1 remaining sample of Class {cls} to User {users_with_class[i % num_users_with_class] + 1}")
                
                # Track remaining sample assignment
                class_distributions_per_user[users_with_class[i % num_users_with_class]][cls] += 1
    
    # Store the class assignments for each user
    for i in range(num_users):
        user_classes = n_list[i]
        classes_list.append(user_classes)
        classes_list_gt.append(user_classes)  # Ground-truth class assignment tracking for future evaluation

    # Print the final sample count for each user
    print("\nFinal Class Sample Distribution Across Users:")
    for i in range(num_users):
        print(f"User {i + 1}: Total samples assigned = {len(dict_users[i])}, Class distribution = {class_distributions_per_user[i]}")
    
    # Return user_groups (dict_users), classes_list, and classes_list_gt
    return dict_users, classes_list, classes_list_gt

def cifar10_noniid_lt(args, test_dataset, num_users, classes_list):
    # Initialize the number of shards and samples per shard
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    labels = np.array(test_dataset.targets)
    
    print(f"Total number of test samples: {len(labels)}")

    # Organize the sample indices by class
    indices_per_class = {cls: np.where(labels == cls)[0].tolist() for cls in np.unique(labels)}
    
    # Print the initial number of samples per class
    print("\nInitial Number of Test Samples per Class:")
    for cls, indices in indices_per_class.items():
        print(f"Class {cls}: {len(indices)} samples")
    
    # Shuffle indices for each class for randomness
    for cls in indices_per_class:
        random.shuffle(indices_per_class[cls])

    # Distribute test samples to users based on their assigned classes
    for i in range(num_users):
        k = args.test_shots  # Number of shots per class for testing
        classes = classes_list[i]  # The classes assigned to this user
        print(f"\nUser {i + 1}: Local test classes: {classes}")

        user_data = np.array([], dtype='int64')
        class_samples = {}  # Track the number of samples per class

        for each_class in classes:
            num_class_samples = len(indices_per_class[each_class])
            users_with_class = [idx for idx, user_classes in enumerate(classes_list) if each_class in user_classes]
            num_users_with_class = len(users_with_class)

            # Calculate how many samples each user should get for this class
            samples_per_user = num_class_samples // num_users_with_class
            
            # Assign samples to this user
            sampled_data = indices_per_class[each_class][:samples_per_user]
            indices_per_class[each_class] = indices_per_class[each_class][samples_per_user:]  # Remove assigned samples from list
            user_data = np.concatenate((user_data, sampled_data), axis=0)
            
            # Track how many samples were assigned
            class_samples[each_class] = len(sampled_data)

        dict_users[i] = user_data  # Assign data to this user

        # Print the number of samples for each class for this user
        print(f"User {i + 1}: Class samples distribution: {class_samples}")

    # Final print statement for verification
    print("\nFinal Class Sample Distribution Across Users:")
    for i in range(num_users):
        print(f"User {i + 1}: Total samples assigned = {len(dict_users[i])}")

    return dict_users

def cifar_iid(dataset, num_users):

    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    
    return dict_users

def cifar10_noniid_Dirichlet(args, dataset, num_users, alpha):
    num_classes = args.num_classes
    num_samples = len(dataset)
    labels = np.array(dataset.targets)
    
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    proportions_list = []
    used_idxs = set()

    min_sample = 20
    for class_idx in range(num_classes):
        idxs_class = np.where(labels == class_idx)[0]
        np.random.shuffle(idxs_class)
        idxs_class = np.array([idx for idx in idxs_class if idx not in used_idxs])
        proportions = np.random.dirichlet(np.repeat(alpha, num_users))
        proportions = proportions / proportions.sum()
        proportions_list.append(proportions)

        sum_proportions = (np.cumsum(proportions) * len(idxs_class)).astype(int)[:-1]
        idxs_split = np.split(idxs_class, sum_proportions)
        
        for user_idx, idxs in enumerate(idxs_split):
            if len(idxs) > 2 and len(idxs) < min_sample:  
                idxs_available = np.setdiff1d(idxs_class, np.concatenate(list(dict_users.values())))
                num_needed = min(min_sample - len(idxs), len(idxs_available))
                if num_needed > 0:
                    idxs_needed = np.random.choice(idxs_available, size=num_needed, replace=False)
                    idxs = np.concatenate((idxs, idxs_needed))

            if len(idxs) < (min_sample):
                continue

            dict_users[user_idx] = np.concatenate((dict_users[user_idx], idxs), axis=0)
            used_idxs.update(idxs)
    
    classes_list = []
    classes_list_gt = []

    for user_idx in range(num_users):
        user_classes = np.unique(labels[dict_users[user_idx]])
        classes_list.append(user_classes)
        classes_list_gt.append(user_classes)

    return dict_users, classes_list, classes_list_gt, proportions_list

def cifar10_noniid_Dirichlet_lt(args, test_dataset, num_users, proportions_list):
    labels = np.array(test_dataset.targets)
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    # For each class in the dataset, distribute samples to clients
    for class_idx in range(args.num_classes):
        idxs_class = np.where(labels == class_idx)[0]
        #print(f'class_idx: {class_idx} -> {len(idxs_class)}')
        np.random.shuffle(idxs_class)
        proportions = proportions_list[class_idx]
        sum_proportions = (np.cumsum(proportions) * len(idxs_class)).astype(int)[:-1]
        idxs_split = np.split(idxs_class, sum_proportions)
        #print(type(idxs_split))
        for user_idx, idxs in enumerate(idxs_split):
            #print(f'user_idx: {user_idx} -> {len(idxs)}')
            dict_users[user_idx] = np.concatenate((dict_users[user_idx], idxs), axis=0)
    
    return dict_users

def cifar100_noniid(args, dataset, num_users, n_list):
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}  # Initialize user data containers
    labels = np.array(dataset.targets)  # Pre-loaded labels
    
    # Organize the sample indices by class
    indices_per_class = {cls: np.where(labels == cls)[0].tolist() for cls in range(args.num_classes)}
    
    # Print the initial number of samples per class
    print("\nInitial Number of Samples per Class:")
    for cls, indices in indices_per_class.items():
        print(f"Class {cls}: {len(indices)} samples")
    
    # Track total samples assigned to each user and the classes they've received
    class_distributions_per_user = {i: {} for i in range(num_users)}
    
    # Initialize lists for tracking class assignments
    classes_list = []
    classes_list_gt = []
    
    # Distribute samples to users based on their assigned classes in `n_list`
    for cls in range(args.num_classes):
        users_with_class = [i for i, user_classes in enumerate(n_list) if cls in user_classes]
        num_users_with_class = len(users_with_class)
        
        if num_users_with_class > 0:
            # Total samples for this class
            total_samples_for_class = len(indices_per_class[cls])
            print(f"\nDistributing {total_samples_for_class} samples of Class {cls} among {num_users_with_class} users")
            
            # Number of samples each user should get
            samples_per_user = total_samples_for_class // num_users_with_class
            print(f"Each user gets {samples_per_user} samples for Class {cls}")
            
            # Shuffle indices for randomness
            random.shuffle(indices_per_class[cls])
            
            # Distribute the samples evenly to users who need the class
            for i, user_id in enumerate(users_with_class):
                start_idx = i * samples_per_user
                end_idx = start_idx + samples_per_user
                sampled_data = indices_per_class[cls][start_idx:end_idx]
                dict_users[user_id] = np.concatenate((dict_users[user_id], sampled_data), axis=0)
                
                # Print the samples assigned to each user
                print(f"Assigned {len(sampled_data)} samples of Class {cls} to User {user_id + 1}")
                
                # Track sample assignment for class in class_distributions_per_user
                class_distributions_per_user[user_id][cls] = len(sampled_data)
            
            # Handle remaining samples and distribute them round-robin
            remaining_samples = indices_per_class[cls][samples_per_user * num_users_with_class:]
            for i, sample in enumerate(remaining_samples):
                dict_users[users_with_class[i % num_users_with_class]] = np.concatenate(
                    (dict_users[users_with_class[i % num_users_with_class]], [sample]), axis=0
                )
                print(f"Assigned 1 remaining sample of Class {cls} to User {users_with_class[i % num_users_with_class] + 1}")
                
                # Track remaining sample assignment
                class_distributions_per_user[users_with_class[i % num_users_with_class]][cls] += 1
    
    # Store the class assignments for each user
    for i in range(num_users):
        user_classes = n_list[i]
        classes_list.append(user_classes)
        classes_list_gt.append(user_classes)  # Ground-truth class assignment tracking for future evaluation

    # Print the final sample count for each user
    print("\nFinal Class Sample Distribution Across Users:")
    for i in range(num_users):
        print(f"User {i + 1}: Total samples assigned = {len(dict_users[i])}, Class distribution = {class_distributions_per_user[i]}")
    
    # Return user_groups (dict_users), classes_list, and classes_list_gt
    return dict_users, classes_list, classes_list_gt

def cifar100_noniid_lt(args, test_dataset, num_users, classes_list):
    # Initialize the number of shards and samples per shard
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    labels = np.array(test_dataset.targets)
    
    print(f"Total number of test samples: {len(labels)}")

    # Organize the sample indices by class
    indices_per_class = {cls: np.where(labels == cls)[0].tolist() for cls in np.unique(labels)}
    
    # Print the initial number of samples per class
    print("\nInitial Number of Test Samples per Class:")
    for cls, indices in indices_per_class.items():
        print(f"Class {cls}: {len(indices)} samples")
    
    # Shuffle indices for each class for randomness
    for cls in indices_per_class:
        random.shuffle(indices_per_class[cls])

    # Distribute test samples to users based on their assigned classes
    for i in range(num_users):
        k = args.test_shots  # Number of shots per class for testing
        classes = classes_list[i]  # The classes assigned to this user
        print(f"\nUser {i + 1}: Local test classes: {classes}")

        user_data = np.array([], dtype='int64')
        class_samples = {}  # Track the number of samples per class

        for each_class in classes:
            num_class_samples = len(indices_per_class[each_class])
            users_with_class = [idx for idx, user_classes in enumerate(classes_list) if each_class in user_classes]
            num_users_with_class = len(users_with_class)

            # Calculate how many samples each user should get for this class
            samples_per_user = num_class_samples // num_users_with_class
            
            # Assign samples to this user
            sampled_data = indices_per_class[each_class][:samples_per_user]
            indices_per_class[each_class] = indices_per_class[each_class][samples_per_user:]  # Remove assigned samples from list
            user_data = np.concatenate((user_data, sampled_data), axis=0)
            
            # Track how many samples were assigned
            class_samples[each_class] = len(sampled_data)

        dict_users[i] = user_data  # Assign data to this user

        # Print the number of samples for each class for this user
        print(f"User {i + 1}: Class samples distribution: {class_samples}")

    # Final print statement for verification
    print("\nFinal Class Sample Distribution Across Users:")
    for i in range(num_users):
        print(f"User {i + 1}: Total samples assigned = {len(dict_users[i])}")

    return dict_users

def cifar100_noniid_Dirichlet(args, dataset, train_labels, num_users, alpha):
    num_classes = args.num_classes
    num_samples = len(dataset)
    labels = train_labels

    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    proportions_list = []
    used_idxs = set()
    min_sample = 10

    for class_idx in range(num_classes):
        idxs_class = np.where(labels == class_idx)[0]
        np.random.shuffle(idxs_class)
        idxs_class = np.array([idx for idx in idxs_class if idx not in used_idxs])
        proportions = np.random.dirichlet(np.repeat(alpha, num_users))
        proportions = proportions / proportions.sum()
        proportions_list.append(proportions)
        sum_proportions = (np.cumsum(proportions) * len(idxs_class)).astype(int)[:-1]
        idxs_split = np.split(idxs_class, sum_proportions)
        
        for user_idx, idxs in enumerate(idxs_split):
            if len(idxs) > 0 and len(idxs) < min_sample:
                idxs_available = np.setdiff1d(idxs_class, np.concatenate(list(dict_users.values())))
                num_needed = min(min_sample - len(idxs), len(idxs_available))
                if num_needed > 0:
                    idxs_needed = np.random.choice(idxs_available, size=num_needed, replace=False)
                    idxs = np.concatenate((idxs, idxs_needed))
            
            if len(idxs) < (min_sample):
                continue 

            dict_users[user_idx] = np.concatenate((dict_users[user_idx], idxs), axis=0)
            used_idxs.update(idxs)
    
    classes_list = []
    classes_list_gt = []

    for user_idx in range(num_users):
        user_classes = np.unique(labels[dict_users[user_idx]])
        classes_list.append(user_classes)
        classes_list_gt.append(user_classes)

    for user_idx in range(num_users):
        print(f'classes_list_gt: {classes_list_gt[user_idx]}')

    return dict_users, classes_list, classes_list_gt, proportions_list

def cifar100_noniid_Dirichlet_lt(args, test_dataset, num_users, proportions_list):
    labels = np.array(test_dataset.targets)
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    for class_idx in range(args.num_classes):
        idxs_class = np.where(labels == class_idx)[0]
        np.random.shuffle(idxs_class)
        proportions = proportions_list[class_idx]
        sum_proportions = (np.cumsum(proportions) * len(idxs_class)).astype(int)[:-1]
        idxs_split = np.split(idxs_class, sum_proportions)
        #print(type(idxs_split))
        for user_idx, idxs in enumerate(idxs_split):
            #print(f'user_idx: {user_idx} -> {len(idxs)}')
            dict_users[user_idx] = np.concatenate((dict_users[user_idx], idxs), axis=0)
    
    #Print the number of samples each client has in each class
    for user_idx in range(num_users):
        print(f'Client {user_idx}:')
        user_class_counts = np.zeros(args.num_classes, dtype=int)
        for class_idx in range(args.num_classes):
            user_class_counts[class_idx] = np.sum(labels[dict_users[user_idx]] == class_idx)
        for class_idx in range(args.num_classes):
            print(f'  Class {class_idx}: {user_class_counts[class_idx]} samples')
        print(f'Total samples: {len(dict_users[user_idx])}')
        print('-' * 30)

    return dict_users

def tinyimagenet_noniid(args, dataset, train_labels, num_users, n_list):
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}  # Initialize user data containers
    #labels = np.array([label for _, label in dataset.samples])  # Extract labels
    labels = train_labels
    # Organize the sample indices by class
    indices_per_class = {cls: np.where(labels == cls)[0].tolist() for cls in range(args.num_classes)}
    
    # Print the initial number of samples per class
    print("\nInitial Number of Samples per Class:")
    for cls, indices in indices_per_class.items():
        print(f"Class {cls}: {len(indices)} samples")
    
    # Track total samples assigned to each user and the classes they've received
    class_distributions_per_user = {i: {} for i in range(num_users)}
    
    # Initialize lists for tracking class assignments
    classes_list = []
    classes_list_gt = []
    
    # Distribute samples to users based on their assigned classes in `n_list`
    for cls in range(args.num_classes):
        users_with_class = [i for i, user_classes in enumerate(n_list) if cls in user_classes]
        num_users_with_class = len(users_with_class)
        
        if num_users_with_class > 0:
            # Total samples for this class
            total_samples_for_class = len(indices_per_class[cls])
            print(f"\nDistributing {total_samples_for_class} samples of Class {cls} among {num_users_with_class} users")
            
            # Number of samples each user should get
            samples_per_user = total_samples_for_class // num_users_with_class
            print(f"Each user gets {samples_per_user} samples for Class {cls}")
            
            # Shuffle indices for randomness
            random.shuffle(indices_per_class[cls])
            
            # Distribute the samples evenly to users who need the class
            for i, user_id in enumerate(users_with_class):
                start_idx = i * samples_per_user
                end_idx = start_idx + samples_per_user
                sampled_data = indices_per_class[cls][start_idx:end_idx]
                dict_users[user_id] = np.concatenate((dict_users[user_id], sampled_data), axis=0)
                
                # Print the samples assigned to each user
                print(f"Assigned {len(sampled_data)} samples of Class {cls} to User {user_id + 1}")
                
                # Track sample assignment for class in class_distributions_per_user
                class_distributions_per_user[user_id][cls] = len(sampled_data)
            
            # Handle remaining samples and distribute them round-robin
            remaining_samples = indices_per_class[cls][samples_per_user * num_users_with_class:]
            for i, sample in enumerate(remaining_samples):
                dict_users[users_with_class[i % num_users_with_class]] = np.concatenate(
                    (dict_users[users_with_class[i % num_users_with_class]], [sample]), axis=0
                )
                print(f"Assigned 1 remaining sample of Class {cls} to User {users_with_class[i % num_users_with_class] + 1}")
                
                # Track remaining sample assignment
                class_distributions_per_user[users_with_class[i % num_users_with_class]][cls] += 1
    
    # Store the class assignments for each user
    for i in range(num_users):
        user_classes = n_list[i]
        classes_list.append(user_classes)
        classes_list_gt.append(user_classes)  # Ground-truth class assignment tracking for future evaluation

    # Print the final sample count for each user
    print("\nFinal Class Sample Distribution Across Users:")
    for i in range(num_users):
        print(f"User {i + 1}: Total samples assigned = {len(dict_users[i])}, Class distribution = {class_distributions_per_user[i]}")
    
    # Return user_groups (dict_users), classes_list, and classes_list_gt
    return dict_users, classes_list, classes_list_gt


def tinyimagenet_noniid_lt(args, test_dataset, num_users, classes_list):
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    labels = np.array([label for _, label in test_dataset.samples])
    
    print(f"Total number of test samples: {len(labels)}")

    # Organize the sample indices by class
    indices_per_class = {cls: np.where(labels == cls)[0].tolist() for cls in np.unique(labels)}
    
    # Print the initial number of samples per class
    print("\nInitial Number of Test Samples per Class:")
    for cls, indices in indices_per_class.items():
        print(f"Class {cls}: {len(indices)} samples")
    
    # Shuffle indices for each class for randomness
    for cls in indices_per_class:
        random.shuffle(indices_per_class[cls])

    # Distribute test samples to users based on their assigned classes
    for i in range(num_users):
        k = args.test_shots  # Number of shots per class for testing
        classes = classes_list[i]  # The classes assigned to this user
        print(f"\nUser {i + 1}: Local test classes: {classes}")

        user_data = np.array([], dtype='int64')
        class_samples = {}  # Track the number of samples per class

        for each_class in classes:
            num_class_samples = len(indices_per_class[each_class])
            users_with_class = [idx for idx, user_classes in enumerate(classes_list) if each_class in user_classes]
            num_users_with_class = len(users_with_class)

            # Calculate how many samples each user should get for this class
            samples_per_user = num_class_samples // num_users_with_class
            
            # Assign samples to this user
            sampled_data = indices_per_class[each_class][:samples_per_user]
            indices_per_class[each_class] = indices_per_class[each_class][samples_per_user:]  # Remove assigned samples from list
            user_data = np.concatenate((user_data, sampled_data), axis=0)
            
            # Track how many samples were assigned
            class_samples[each_class] = len(sampled_data)

        dict_users[i] = user_data  # Assign data to this user

        # Print the number of samples for each class for this user
        print(f"User {i + 1}: Class samples distribution: {class_samples}")

    # Final print statement for verification
    print("\nFinal Class Sample Distribution Across Users:")
    for i in range(num_users):
        print(f"User {i + 1}: Total samples assigned = {len(dict_users[i])}")

    return dict_users


def tinyimagenet_iid(dataset, num_users):
    num_items = int(len(dataset) / num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])

    return dict_users


def tinyimagenet_noniid_Dirichlet(args, dataset, train_labels, num_users, alpha):
    num_classes = args.num_classes
    # labels = np.array([label for _, label in dataset.samples])
    labels = train_labels
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    proportions_list = []
    used_idxs = set()

    min_sample = 20
    for class_idx in range(num_classes):
        idxs_class = np.where(labels == class_idx)[0]
        np.random.shuffle(idxs_class)
        idxs_class = np.array([idx for idx in idxs_class if idx not in used_idxs])
        proportions = np.random.dirichlet(np.repeat(alpha, num_users))
        proportions = proportions / proportions.sum()
        proportions_list.append(proportions)

        sum_proportions = (np.cumsum(proportions) * len(idxs_class)).astype(int)[:-1]
        idxs_split = np.split(idxs_class, sum_proportions)
        
        for user_idx, idxs in enumerate(idxs_split):
            if len(idxs) > 2 and len(idxs) < min_sample:  
                idxs_available = np.setdiff1d(idxs_class, np.concatenate(list(dict_users.values())))
                num_needed = min(min_sample - len(idxs), len(idxs_available))
                if num_needed > 0:
                    idxs_needed = np.random.choice(idxs_available, size=num_needed, replace=False)
                    idxs = np.concatenate((idxs, idxs_needed))

            if len(idxs) < (min_sample/2):
                continue

            dict_users[user_idx] = np.concatenate((dict_users[user_idx], idxs), axis=0)
            used_idxs.update(idxs)
    
    classes_list = []
    classes_list_gt = []

    for user_idx in range(num_users):
        user_classes = np.unique(labels[dict_users[user_idx]])
        classes_list.append(user_classes)
        classes_list_gt.append(user_classes)

    for user_idx in range(num_users):
        print(f'Client {user_idx}:')
        user_class_counts = np.zeros(num_classes, dtype=int)
        for class_idx in range(num_classes):
            user_class_counts[class_idx] = np.sum(labels[dict_users[user_idx]] == class_idx)
        print(f'Total samples: {len(dict_users[user_idx])} classes_list_gt: {classes_list_gt[user_idx]}')
        print('-' * 30)

    return dict_users, classes_list, classes_list_gt, proportions_list

def tinyimagenet_noniid_Dirichlet_lt(args, test_dataset, num_users, proportions_list):
    labels = np.array([label for _, label in test_dataset.samples])
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}

    for class_idx in range(args.num_classes):
        idxs_class = np.where(labels == class_idx)[0]
        np.random.shuffle(idxs_class)
        proportions = proportions_list[class_idx]
        sum_proportions = (np.cumsum(proportions) * len(idxs_class)).astype(int)[:-1]
        idxs_split = np.split(idxs_class, sum_proportions)
        
        for user_idx, idxs in enumerate(idxs_split):
            dict_users[user_idx] = np.concatenate((dict_users[user_idx], idxs), axis=0)

    
    # Print the number of samples each client has in each class
    for user_idx in range(num_users):
        print(f'Client {user_idx}:')
        user_class_counts = np.zeros(args.num_classes, dtype=int)
        for class_idx in range(args.num_classes):
            user_class_counts[class_idx] = np.sum(labels[dict_users[user_idx]] == class_idx)
        print(f'Total samples: {len(dict_users[user_idx])}')
        print('-' * 30)

    return dict_users

if __name__ == '__main__':
    dataset_train = datasets.MNIST('./data/mnist/', train=True, download=True,
                                   transform=transforms.Compose([
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,),
                                                            (0.3081,))
                                   ]))
    num = 100
    
