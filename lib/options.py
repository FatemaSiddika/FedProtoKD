import argparse

def args_parser():
    parser = argparse.ArgumentParser()

    parser.add_argument('--rounds', type=int, default = 50, help="number of rounds of training")
    parser.add_argument('--num_users', type=int, default=10, help="number of users: K")
    parser.add_argument('--frac', type=float, default=1.0, help='the fraction of clients: C')
    parser.add_argument('--local_train_ep', type=int, default=5, help="the number of local episodes: E")
    parser.add_argument('--global_epochs', type=int, default=10, help="global model epochs")
    parser.add_argument('--local_trn_g_data', type=int, default=5, help="epochs of updating local model by training with global data")
    parser.add_argument('--local_bs', type=int, default=32, help="local batch size: B")
    parser.add_argument('--global_bs', type=int, default=16, help="global batch size: B")
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.5, help='Adam momentum (default: 0.5)')
   
    parser.add_argument('--model', type=str, default='resnet34', help='model name')
    parser.add_argument('--alg', type=str, default='fedproto', help="algorithms")
    parser.add_argument('--mode', type=str, default='task_heter', help="mode")
    parser.add_argument('--num_channels', type=int, default=1, help="number of channels of imgs")
    parser.add_argument('--norm', type=str, default='batch_norm', help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32, help="number of filters for conv nets -- 32 for mini-imagenet, 64 for omiglot.")
    parser.add_argument('--max_pool', type=str, default='True', help="Whether use max pooling rather than strided convolutions")

    parser.add_argument('--data_dir', type=str, default='../data/', help="directory of dataset")
    parser.add_argument('--dataset', type=str, default='cifar10', help="name of dataset")
    parser.add_argument('--device', type=str, default='cuda:0', help="name of device")
    parser.add_argument('--client_dataset_save_path', type=str, default='"', help="client_dataset_save_path")
    parser.add_argument('--models_save', type=str, default='"', help="models_save")
    parser.add_argument('--global_model_name', type=str, default='resnet34', help="global_model_name")
    
    parser.add_argument('--num_classes', type=int, default=10, help="number of classes")
    parser.add_argument('--gpu', default=0, help="To use cuda, set to a specific GPU ID. Default set to use CPU.")
    parser.add_argument('--optimizer', type=str, default='adam', help="type f optimizer")
    parser.add_argument('--iid', type=int, default=0, help='Default 1 set to IID. Set to 0 for non-IID.')
    parser.add_argument('--unequal', type=int, default=0, help='whether to use unequal data splits for non-i.i.d setting (use 0 for equal splits)')
    parser.add_argument('--stopping_rounds', type=int, default=10, help='rounds of early stopping')
    parser.add_argument('--verbose', type=int, default=1, help='verbose')
    parser.add_argument('--seed', type=int, default=1234, help='random seed')
    parser.add_argument('--test_ep', type=int, default=10, help="num of test episodes for evaluation")

    parser.add_argument('--ways', type=int, default=3, help="num of classes")
    parser.add_argument('--shots', type=int, default=100, help="num of shots")
    parser.add_argument('--train_shots_max', type=int, default=110, help="num of shots")
    parser.add_argument('--test_shots', type=int, default=15, help="num of shots")
    parser.add_argument('--stdev', type=int, default=2, help="stdev of ways")
    parser.add_argument('--ft_round', type=int, default=10, help="round of fine tuning")
    parser.add_argument('--k', type=int, default=3, help="number of class in shards dataset")
    parser.add_argument('--alpha', type=float, default=0.1, help="alpha in Dirichlet distribution")
    parser.add_argument('--weight_protos', type=int, default=0, help="weighted avg of protos value in the loss function") 

    parser.add_argument('--theta', type=float, default=0.5, help="weight of proto loss")
    parser.add_argument('--big0', type=float, default=0.8, help="selected samples ratio using filtering from the subset public data")
    parser.add_argument('--epsilon', type=float, default=0.4, help="weight of MSE in equation 16")
    parser.add_argument('--gamma', type=float, default=0.5, help="weight of CE in equation 15")
    parser.add_argument("--curr_g_round", type=int, default=0, help="current global round")
    
    parser.add_argument('--loss_adjust_and_kdhtfl', type=int, default=1, help="loss_adjust and kdhtfl both in the global model training 1 or base paper 0")
    parser.add_argument('--loss_adjust', type=int, default=0, help="loss_adjust in the global model training 1 or base paper 0")
    parser.add_argument('--kdhtfl', type=int, default=0, help="hyperNetwork 1 or base paper 0")
    parser.add_argument('--FedProto', type=int, default=0, help="FedProto 1 or base paper 0")

    parser.add_argument('--margin', type=float, default=50.0, help="marin of update L_reg, small 0.1 to 0.5, Medium 1.0 to 3.0")
    parser.add_argument('--lambda_reg', type=float, default=0.5, help="lambda_reg value for adjusting the L2 distance to regularization in the FL server trainning")
    parser.add_argument("--temperature", type=float, default=2.0, help="temperature for logits")
    parser.add_argument("--only_logits_loss", type=int, default=0, help="only_logits_loss")
    parser.add_argument("--delta_max", type=float, default=0.0005, help="if public data size is large make it laer")
    parser.add_argument("--is_apply_ce_adjust_weight", type=int, default=0, help="is_apply_ce_adjust_weight for CE loss")
    parser.add_argument("--IsPretrained", type=int, default=0, help="IsPretrained local model")
    
    parser.add_argument('--IsSimpleAvgAggregation', type=int, default=0, help="only simple avg of prototype")
    parser.add_argument("--adaptive_margin", type=int, default=1, help="Is determine adaptive margin in the FL Server regularization")
    parser.add_argument('--IsLogitsApply', type=int, default=1, help="added logits sample rank with the weighted prototype aggregation")
    parser.add_argument('--RankAlpha', type=float, default=0.5, help="Importance on rank and prototype ranking")
    parser.add_argument("--apply_local_regularization", type=int, default=0, help="KD + proto_loss + regul loss -> apply local model training regularization")
    parser.add_argument("--hyper_network", type=int, default=0, help="apply hyper_network to the local trainning model")
    parser.add_argument("--proto_comn_dim", type=int, default=512, help="dim of TGP")
    parser.add_argument("--local_learnable_layer", type=int, default=1, help="learnable layer in the clients models")

    parser.add_argument("--compute_hard_contrastive_loss", type=int, default=0, help="compute_hard_contrastive_loss")
    parser.add_argument("--class_wise_margin", type=int, default=1, help="assign class wise max margin in TGP")
    parser.add_argument("--sample_filter_ablation", type=int, default=0, help="if 1, then use top 70 perc samples to test the global model")
    parser.add_argument('--output_file', type=str, default='"', help="output_file txt file name")
    parser.add_argument("--data_pathological", type=int, default=0, help="if 1, data pathological k classes to the user")

    parser.add_argument("--FedTGP", type=int, default=0, help="if 1, will not apply the adjusted_ce_loss, only apply CE loss")
    parser.add_argument("--ACTGP_epoch", type=int, default=100, help="default epoch of ACTGP is 100")

    parser.add_argument("--proximal_regularization", type=float, default=1, help="proximal_regularization for FedProx")
    parser.add_argument("--FedProtoKD", type=int, default=1, help="FedProtoKD model run")
    parser.add_argument("--FedProx", type=int, default=0, help="FedProx model run")
    parser.add_argument("--IsHomogeneousModel", type=int, default=0, help="default 0, all the models in client side is same, otherwise heterogeneous models")

    parser.add_argument("--epoch_settings", type=int, default=0, help="enable diff epoch settings for local and global models")
    parser.add_argument("--user_settings", type=int, default=0, help="enable diffent numbe user settigs")
    parser.add_argument("--practical_settings", type=int, default=0, help="enable different alpha settings for diri data distribution")
    parser.add_argument("--user_idx", type=list, default=[], help="user_idx user list")
    
    parser.add_argument("--CE_adjust_clients_KD", type=int, default=0, help="if 1, then use CE_adjust_clients_KD while updating the local model with global data and updated logits")

    parser.add_argument("--public_subset_size", type=int, default=5000, help="data smaple size in public dataset")

    args = parser.parse_args()
    return args
