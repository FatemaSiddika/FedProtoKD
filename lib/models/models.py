#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as models


# split an original model into a base and a head
class BaseHeadSplit(nn.Module):
    def __init__(self, args, cid):
        super().__init__()

        self.base = eval(args.models[cid % len(args.models)])
        head = None # you may need more code for pre-existing heterogeneous heads
        if hasattr(self.base, 'heads'):
            head = self.base.heads
            self.base.heads = nn.AdaptiveAvgPool1d(args.feature_dim)
        elif hasattr(self.base, 'head'):
            head = self.base.head
            self.base.head = nn.AdaptiveAvgPool1d(args.feature_dim)
        elif hasattr(self.base, 'fc'):
            head = self.base.fc
            self.base.fc = nn.AdaptiveAvgPool1d(args.feature_dim)
        elif hasattr(self.base, 'classifier'):
            head = self.base.classifier
            self.base.classifier = nn.AdaptiveAvgPool1d(args.feature_dim)
        else:
            raise('The base model does not have a classification head.')

        if hasattr(args, 'heads'):
            self.head = eval(args.heads[cid % len(args.heads)])
        else:
            self.head = nn.Linear(args.feature_dim, args.num_classes)
        
    def forward(self, x):
        out = self.base(x)
        out = self.head(out)
        return out

class Head(nn.Module):
    def __init__(self, num_classes=10, hidden_dims=[512]):
        super().__init__()
        hidden_dims.append(num_classes)

        layers = []
        for idx in range(1, len(hidden_dims)):
            layers.append(nn.Linear(hidden_dims[idx-1], hidden_dims[idx]))
            layers.append(nn.ReLU(inplace=True))

        self.fc = nn.Sequential(*layers)

    def forward(self, rep):
        out = self.fc(rep)
        return out

###########################################################

class MLP(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out):
        super(MLP, self).__init__()
        self.layer_input = nn.Linear(dim_in, dim_hidden)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout()
        self.layer_hidden = nn.Linear(dim_hidden, dim_out)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = x.view(-1, x.shape[1]*x.shape[-2]*x.shape[-1])
        x = self.layer_input(x)
        x = self.dropout(x)
        x = self.relu(x)
        x = self.layer_hidden(x)
        return self.softmax(x)

class CNNFemnist(nn.Module):
    def __init__(self, args):
        super(CNNFemnist, self).__init__()
        self.conv1 = nn.Conv2d(args.num_channels, 10, kernel_size=3)
        self.conv2 = nn.Conv2d(10, args.out_channels, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(int(16820/20*args.out_channels), 50)
        self.fc2 = nn.Linear(50, args.num_classes)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, x.shape[1]*x.shape[2]*x.shape[3])
        x1 = F.relu(self.fc1(x))
        x = F.dropout(x1, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1), x1

class CNNMnist(nn.Module):
    def __init__(self, args):
        super(CNNMnist, self).__init__()
        self.conv1 = nn.Conv2d(args.num_channels, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, args.out_channels, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(int(320/20*args.out_channels), 50)
        self.fc2 = nn.Linear(50, args.num_classes)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, x.shape[1]*x.shape[2]*x.shape[3])
        x1 = F.relu(self.fc1(x))
        x = F.dropout(x1, training=self.training)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1), x1

class CNNFashion_Mnist(nn.Module):
    def __init__(self, args):
        super(CNNFashion_Mnist, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2))
        self.fc = nn.Linear(7*7*32, 10)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

class Lenet(nn.Module):
    def __init__(self, args):
        super(Lenet, self).__init__()
        self.n_cls = 10
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=5)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(64 * 5 * 5, 384)
        self.fc2 = nn.Linear(384, 192)
        self.fc3 = nn.Linear(192, self.n_cls)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 5 * 5)
        x1 = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x1))
        x = self.fc3(x)

        return F.log_softmax(x, dim=1), x1
    
class Hypernetwork(nn.Module):
    def __init__(self, input_channels, hidden_size, output_size):
        super(Hypernetwork, self).__init__()  # Properly initializing the parent class
        self.fc1 = nn.Linear(input_channels, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, proto_features):
        x = F.relu(self.fc1(proto_features))
        adjustments = self.fc2(x)
        return adjustments
    
class Trainable_prototypes3D(nn.Module):
    def __init__(self, num_classes, server_hidden_dim, feature_dim, spatial_size, device):
        super().__init__()

        self.device = device
        self.spatial_size = spatial_size
        self.feature_dim = feature_dim

        # Embedding for the class labels
        self.embedings = nn.Embedding(num_classes, feature_dim)

        # Replace linear layers with conv layers to handle 3D input
        self.conv1 = nn.Conv2d(in_channels=feature_dim, out_channels=server_hidden_dim, kernel_size=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=server_hidden_dim, out_channels=feature_dim, kernel_size=1)

    def forward(self, class_id):
        class_id = torch.tensor(class_id, device=self.device)

        # Embedding lookup
        emb = self.embedings(class_id)

        # Expand the embedding to match the spatial size [B, C, 7, 7] or [B, C, 1, 1]
        emb = emb.view(-1, self.feature_dim, 1, 1)
        emb = emb.expand(-1, -1, *self.spatial_size)

        # Pass through convolutional layers
        out = self.conv1(emb)  # Shape: [B, server_hidden_dim, 7, 7]
        out = self.relu(out)
        out = self.conv2(out)  # Shape: [B, feature_dim, 7, 7]

        return out


class Trainable_prototypes(nn.Module):
    def __init__(self, num_classes, server_hidden_dim, feature_dim, device):
        super().__init__()

        self.device = device
        self.feature_dim = feature_dim

        # Embedding for the class labels
        self.embeddings = nn.Embedding(num_classes, feature_dim)

        # Replace convolutional layers with linear layers to handle 1D input
        self.fc1 = nn.Linear(feature_dim, server_hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(server_hidden_dim, feature_dim)

    def forward(self, class_id):
        # class_id = torch.tensor(class_id, device=self.device)
        if not isinstance(class_id, torch.Tensor):
            class_id = torch.tensor(class_id, device=self.device)
        else:
            class_id = class_id.to(self.device)

        # Embedding lookup: [B, feature_dim]
        emb = self.embeddings(class_id)

        # Pass through fully connected layers
        out = self.fc1(emb)  # Shape: [B, server_hidden_dim]
        out = self.relu(out)
        out = self.fc2(out)  # Shape: [B, feature_dim]

        return out

class AttentionProtoAligner3D(nn.Module):
    def __init__(self, input_dims, target_dim):
        super().__init__()
        self.target_dim = target_dim
        
        # Linear layers for channel dimension alignment
        self.query_layer = nn.Linear(max(input_dims), target_dim)
        self.key_layer = nn.Linear(max(input_dims), target_dim)
        self.value_layer = nn.Linear(max(input_dims), target_dim)

    def forward(self, proto):
        # Ensure the input is 3D: e.g., [512, 1, 1], [512, 7, 7], [2048, 1, 1], [2048, 7, 7]
        if proto.dim() != 3:
            raise ValueError(f"Expected a 3D tensor, but got a tensor with dimensions: {proto.dim()}")

        # Handle different spatial dimensions
        if proto.size(2) == 1 and proto.size(0) in [512, 2048]:
            # Flatten the prototype for [512, 1, 1] or [2048, 1, 1]
            proto_flattened = proto.view(proto.size(0))  # Flatten to [512] or [2048]
        elif proto.size(2) == 7 and proto.size(0) in [512, 2048]:
            # Flatten the prototype for [512, 7, 7] or [2048, 7, 7]
            proto_flattened = proto.view(proto.size(0) * 7 * 7)  # Flatten to [512 * 7 * 7] or [2048 * 7 * 7]
        else:
            raise ValueError(f"Unexpected spatial dimensions for prototype: {proto.size()}")

        # Apply query, key, and value layers for transformation
        query = self.query_layer(proto_flattened)  # Shape: [target_dim]
        key = self.key_layer(proto_flattened)      # Shape: [target_dim]
        value = self.value_layer(proto_flattened)  # Shape: [target_dim]

        # Compute attention scores: dot product between query and key
        attention_scores = F.softmax(torch.dot(query, key), dim=-1)  # Now a scalar

        # Apply attention scores to the value
        attended_value = attention_scores * value  # Shape: [target_dim]

        # Reshape back to original spatial dimensions
        if proto.size(2) == 1:
            aligned_proto = attended_value.view(self.target_dim, 1, 1)  # Reshape back to [target_dim, 1, 1]
        elif proto.size(2) == 7:
            aligned_proto = attended_value.view(self.target_dim, 7, 7)  # Reshape back to [target_dim, 7, 7]

        return aligned_proto

class AttentionProtoAligner(nn.Module):
    def __init__(self, input_dims, target_dim):
        super().__init__()
        self.target_dim = target_dim

        # Linear layers for channel dimension alignment
        self.query_layer = nn.Linear(input_dims, target_dim)
        self.key_layer = nn.Linear(input_dims, target_dim)
        self.value_layer = nn.Linear(input_dims, target_dim)
        
        # Optional scaling factor to prevent overly large attention scores
        self.scale = torch.sqrt(torch.FloatTensor([target_dim])).to('cuda')

    def forward(self, proto):
        # Ensure the input is 1D: e.g., [512] or [2048]
        if proto.dim() != 1:
            raise ValueError(f"Expected a 1D tensor, but got a tensor with dimensions: {proto.dim()}")

        # Apply query, key, and value layers for transformation
        query = self.query_layer(proto).unsqueeze(0)  # Shape: [1, target_dim]
        key = self.key_layer(proto).unsqueeze(0)      # Shape: [1, target_dim]
        value = self.value_layer(proto).unsqueeze(0)  # Shape: [1, target_dim]

        # Compute attention scores using scaled dot-product attention
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale  # Shape: [1, 1]
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)  # Shape: [1, 1]

        # Apply attention weights to the value
        attended_value = torch.matmul(attention_weights, value)  # Shape: [1, target_dim]

        return attended_value.squeeze(0)  # Remove batch dimension and return [target_dim]


# class GoogleNet(nn.Module):
#     def __init__(self, proto_comn_dim=512, num_classes=1000, aux_logits=False):
#         super(GoogleNet, self).__init__()
        
#         # Load the GoogleNet model with the given number of classes and aux_logits flag
#         self.googlenet = models.googlenet(pretrained=False, aux_logits=aux_logits, num_classes=num_classes)

#         # Replace the final fully connected layer with a projection layer if needed
#         self.projection = nn.Conv2d(1024, proto_comn_dim, kernel_size=1)

#         # Global average pooling for reducing spatial dimensions
#         self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

#         # Final fully connected layer that projects the output to the number of classes
#         self.fc = nn.Linear(proto_comn_dim, num_classes)
        
#         # Handle auxiliary logits if enabled
#         self.aux_logits = aux_logits
#         if aux_logits:
#             self.aux_fc = nn.Linear(1024, num_classes)  # Auxiliary classifier

#     def forward(self, x):
#         # Standard GoogleNet forward pass
#         x = self.googlenet.conv1(x)
#         x = self.googlenet.maxpool1(x)
#         x = self.googlenet.conv2(x)
#         x = self.googlenet.conv3(x)
#         x = self.googlenet.maxpool2(x)
#         x = self.googlenet.inception3a(x)
#         x = self.googlenet.inception3b(x)
#         x = self.googlenet.maxpool3(x)
#         x = self.googlenet.inception4a(x)
#         x = self.googlenet.inception4b(x)
#         x = self.googlenet.inception4c(x)
#         x = self.googlenet.inception4d(x)
#         x = self.googlenet.inception4e(x)
#         x = self.googlenet.maxpool4(x)
#         x = self.googlenet.inception5a(x)
#         x1 = self.googlenet.inception5b(x)

#         if self.aux_logits and self.googlenet.training:
#             aux_output = self.googlenet.aux2(x)

#         x1_projected = self.projection(x1)

#         x1_projected = self.avgpool(x1_projected)

#         x1_projected = torch.flatten(x1_projected, 1)  # Flatten to [batch_size, 512]

#         logits = self.fc(x1_projected)

#         # print(x1_projected.shape)

#         if self.aux_logits and self.googlenet.training:
#             return logits, aux_output, x1_projected  
#         else:
#             return logits, x1_projected 

# def googlenet(proto_comn_dim, num_classes, aux_logits, **kwargs):
#     model = GoogleNet(proto_comn_dim,  num_classes, aux_logits, **kwargs)
#     return model



class GoogleNet(nn.Module):
    def __init__(self, proto_comn_dim=512, num_classes=1000, aux_logits=False):
        super(GoogleNet, self).__init__()
        
        # 1. Load Backbone
        self.googlenet = models.googlenet(pretrained=False, aux_logits=aux_logits, num_classes=num_classes)
        self.aux_logits = aux_logits

        # 2. Projection (1024 -> 512)
        # Note: Conv2d(1024->512) followed by AvgPool is mathematically 
        # identical to AvgPool followed by Linear(1024->512).
        self.projection = nn.Conv2d(1024, proto_comn_dim, kernel_size=1)

        # 3. Pooling and Classification
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(proto_comn_dim, num_classes)
        
    def forward(self, x):
        # Access sub-modules directly from the loaded googlenet instance
        x = self.googlenet.conv1(x)
        x = self.googlenet.maxpool1(x)
        x = self.googlenet.conv2(x)
        x = self.googlenet.conv3(x)
        x = self.googlenet.maxpool2(x)

        x = self.googlenet.inception3a(x)
        x = self.googlenet.inception3b(x)
        x = self.googlenet.maxpool3(x)

        x = self.googlenet.inception4a(x)
        x = self.googlenet.inception4b(x)
        x = self.googlenet.inception4c(x)
        x = self.googlenet.inception4d(x)

        # --- CORRECT AUX LOCATION (After 4d) ---
        aux_output = None
        if self.aux_logits and self.training:
            aux_output = self.googlenet.aux2(x)
        # ---------------------------------------

        x = self.googlenet.inception4e(x)
        x = self.googlenet.maxpool4(x)
        x = self.googlenet.inception5a(x)
        x1 = self.googlenet.inception5b(x)

        # --- Projection & Classification ---
        # 1. Project channels (1024 -> 512) while still spatial
        x1_projected = self.projection(x1)
        
        # 2. Pool to 1x1
        x1_projected = self.avgpool(x1_projected)
        
        # 3. Flatten
        x1_projected = torch.flatten(x1_projected, 1)

        # 4. Classify
        logits = self.fc(x1_projected)

        if self.aux_logits and self.training:
            return logits, aux_output, x1_projected  
        else:
            return logits, x1_projected 

def googlenet(proto_comn_dim, num_classes, aux_logits, **kwargs):
    return GoogleNet(proto_comn_dim, num_classes, aux_logits, **kwargs)
