import random
from sklearn.cluster import KMeans
from typing import Any
import numpy as np
import torch
from torch import nn
from data_loader import get_data_loader
import copy


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select_data(config: Any, encoder: nn.Module, sample_set: list,
                select_num: int = None) -> list:
    """
    从样本集中选择一定数量的样本，使用 KMeans 聚类算法来选择距离聚类中心最近的样本。

    参数:
    config (object) -- 配置对象，包含模型的配置和超参数信息
    encoder (nn.Module) -- 句子编码器模型，用于生成输入样本的特征向量
    sample_set (torch.utils.data.Dataset) -- 包含样本的完整数据集
    select_num (int, optional) -- 要选择的样本数，默认为 None（此时选择记忆大小大小样本）

    返回:
    list -- 选择的样本集，包含距离聚类中心最近的样本
    """

    # 获取数据加载器，加载样本集，批次大小为 1，不打乱样本，避免丢失最后一个样本
    data_loader = get_data_loader(config, sample_set, shuffle=False, drop_last=False, batch_size=1)

    # 存储特征向量的列表
    features = []

    # 将模型设置为评估模式
    encoder.eval()

    # 遍历数据加载器中的每个批次
    for step, (_, _, tokens, _) in enumerate(data_loader):
        tokens = tokens.to(config.device)  # 将 token 转移到指定设备
        with torch.no_grad():  # 禁用梯度计算
            try:
                # 如果模型支持返回 `rel_hidden_states`，使用它
                feature = encoder(tokens)[0].rel_hidden_states.cpu()
            except:
                # 如果不支持，则使用模型的默认输出
                feature = encoder(tokens)[0].cpu()

        # 将计算出的特征向量加入特征列表
        features.append(feature)


    # 将特征列表拼接成一个 NumPy 数组
    features = np.concatenate(features)

    # 如果未指定选择样本数，则选择最小值：配置中的记忆大小和样本集的大小
    if select_num is None:
        num_clusters = min(config.memory_size, len(sample_set))
    else:
        num_clusters = min(select_num, len(sample_set))  # 否则选择指定的样本数

    # 使用 KMeans 聚类算法将样本分成 `num_clusters` 个簇
    # distances = KMeans(n_clusters=num_clusters, random_state=0).fit_transform(features)
    kmeans = KMeans(n_clusters=num_clusters, random_state=0)
    distances = kmeans.fit_transform(features)

    # 获取每个簇的样本数量并添加到count列表
    count = []
    labels = kmeans.labels_
    for k in range(num_clusters):
        cluster_count = np.sum(labels == k)
        count.append(cluster_count)
    total = sum(count)
    count_normal = [x / total for x in count]

    # 初始化存储选中样本的列表
    selected_samples = []

    # 对每个簇，选择距离该簇中心最近的样本
    for k in range(num_clusters):
        # 找到距离簇中心最近的样本索引
        sel_index = np.argmin(distances[:, k])
        # 根据索引从样本集中选择样本
        instance = sample_set[sel_index]
        # 将选中的样本加入列表
        selected_samples.append(instance)

    # 返回选中的样本集
    return [selected_samples, count_normal]

def get_proto(config: Any, encoder: nn.Module, memory_set: list, count:list,
              reference_vector: torch.Tensor = None) -> torch.Tensor:
    """
    获取原型向量。通过计算给定记忆集的特征向量的平均值，得到原型向量。

    参数:
    config (object) -- 配置对象，包含模型的配置和超参数信息
    encoder (nn.Module) -- 句子编码器模型，用于生成输入的特征向量
    memory_set (torch.utils.data.Dataset) -- 存储记忆样本的数据集
    reference_vector (torch.Tensor, optional) -- 一个参考向量，如果提供，将与特征向量一起计算

    返回:
    torch.Tensor -- 计算得到的原型向量，形状为 (1, hidden_size)
    """
    # 获取数据加载器，用于加载记忆集的样本
    data_loader = get_data_loader(config, memory_set, shuffle=False, drop_last=False, batch_size=1)

    # 存储特征向量的列表
    features = []

    # 获取编码器的输出维度（假设encoder输出是固定维度的）
    encoder_output_dim = config.encoder_output_size  # 根据你的模型配置定义

    # 将模型设置为评估模式
    encoder.eval()

    # 遍历数据加载器中的每个批次
    for _, (_, _, tokens, _) in enumerate(data_loader):
        # 将输入 token 转移到指定设备
        tokens = torch.stack([x.to(config.device) for x in tokens], dim=0)

        # 使用 `torch.no_grad()` 禁用梯度计算
        with torch.no_grad():
            # 获取特征向量

            rep,_ = encoder(tokens)

        # 将得到的特征向量加入列表
        features.append(rep)

    # 如果提供了参考向量，将其添加到特征列表中并进行归一化
    if reference_vector is not None:
        features.append(reference_vector.unsqueeze(0))  # 将参考向量添加到特征列表
        features = [x / x.norm() for x in features]  # 对每个特征向量进行L2归一化


    # 将所有特征向量拼接在一起
    features = torch.cat(features, dim=0)
    device = features.device

    count_tensor = torch.tensor(count, dtype=features.dtype, device=device).view(-1, 1)
    features = features * count_tensor

    # 计算特征向量的平均值作为原型向量
    # proto = torch.mean(features, dim=0, keepdim=True)
    proto = torch.sum(features, dim=0, keepdim=True)

    return proto  # 返回计算得到的原型向量


def contrastive_loss(config, feature, labels, proto_features=None):
    dot_div_temp = torch.mm(feature, proto_features.T) / config.contrastive_temperature # [batch_size, rel_num]
    dot_div_temp_norm = dot_div_temp - 1.0 / config.contrastive_temperature
    exp_dot_temp = torch.exp(dot_div_temp_norm) + 1e-8 # avoid log(0)

    mask = torch.zeros_like(exp_dot_temp).to(config.device)
    mask.scatter_(1, labels.unsqueeze(1), 1.0)
    cardinalities = torch.sum(mask, dim=1)

    log_prob = -torch.log(exp_dot_temp / torch.sum(exp_dot_temp, dim=1, keepdim=True))
    scloss_per_sample = torch.sum(log_prob*mask, dim=1) / cardinalities
    scloss = torch.mean(scloss_per_sample)

    # ###############
    # with torch.no_grad():
    #     sim = torch.mm(feature, proto_features.T)
    #     neg_sim = torch.scatter(sim, 1, labels.unsqueeze(1), -10.0)
    #     neg_indices = torch.argmax(neg_sim, dim=1)
    #
    # pos_proto = proto_features[labels]
    # neg_proto = proto_features[neg_indices]
    #
    # positive = torch.sum(feature * pos_proto, dim=1)
    # negative = torch.sum(feature * neg_proto, dim=1)
    #
    # marginloss = torch.maximum(config.margin - positive + negative, torch.zeros_like(positive).to(config.device))
    # marginloss = torch.mean(marginloss)
    # ###############
    return scloss# + config.margin_ratio*marginloss


def get_augmentative_data(config, data, data_len):
    index = 0
    data_double = copy.deepcopy(data)
    for i in range(len(data_len)):
        rel_data = data[index: index+data_len[i]]
        index += data_len[i]

        rel_data_temp = copy.deepcopy(rel_data)
        random.shuffle(rel_data_temp)

        for j in range(data_len[i]):
            sample1, sample2 = rel_data[j], rel_data_temp[j]
            tokens1 = sample1['tokens'][1:-1]
            tokens2 = sample2['tokens'][1:-1]
            h_tokens = tokens2[tokens2.index(30522)+1:tokens2.index(30523)]
            t_tokens = tokens2[tokens2.index(30524)+1:tokens2.index(30525)]
            tokens1[tokens1.index(30522)+1: tokens1.index(30523)] = h_tokens
            tokens1[tokens1.index(30524)+1: tokens1.index(30525)] = t_tokens

            tokens = [101] + tokens1 + [102]
            data_double.append({
                'relation': sample1['relation'],
                "tokens": tokens,
                'string': "None"

            })


    aug_data = []
    add_data1 = copy.deepcopy(data_double)
    # add_data1 = copy.deepcopy(data)
    random.shuffle(add_data1)

    aug_data1 = rel_data_augment(config, data_double, add_data1)
    # aug_data1 = rel_data_augment(config, data, add_data1)
    aug_data += data_double
    aug_data += aug_data1
    # aug_data += data
    # aug_data += add_data1
    return aug_data


def rel_data_augment(config, rel_data1, rel_data2):
    aug_data = []
    length = min(len(rel_data1), len(rel_data2))
    for i in range(length):
        sample1, sample2 = rel_data1[i], rel_data2[i]
        input_ids1 = sample1['tokens'][1:-1]
        input_ids2 = sample2['tokens'][1:-1]
        input_ids2.remove(30522)
        input_ids2.remove(30523)
        input_ids2.remove(30524)
        input_ids2.remove(30525)
        length = 512-2-len(input_ids1)
        input_ids2 = input_ids2[:length]
        if i % 2 == 0:
            input_ids = [101] + input_ids1 + input_ids2 + [102]
        else:
            input_ids = [101] + input_ids2 + input_ids1 + [102]
        aug_data.append({
            'relation': sample1['relation'],
            "tokens": input_ids,
            'string': "None"
        })
    return aug_data



