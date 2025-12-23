from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import time
import json
import os
from nni.utils import merge_parameter
from tqdm import tqdm
from model import BertEncoder, ProtoSoftmaxLayer, Experience, eliminate_experiences
from data_loader import get_data_loader
from sampler import data_sampler
from transformers import BertTokenizer,get_cosine_schedule_with_warmup
from sklearn.metrics import f1_score
from config import get_config
import nni
import torch.nn.functional as F
from utils import set_seed, select_data, get_proto, contrastive_loss, get_augmentative_data
default_print = "\033[0m"
blue_print = "\033[1;34;40m"
yellow_print = "\033[1;33;40m"
green_print = "\033[1;32;40m"

def evaluate(config, test_data, seen_relations, rel2id, model = None,encoder=None):
    encoder.eval()
    model.eval()
    num = len(test_data)
    data_loader = get_data_loader(config, test_data, batch_size=8)
    gold = []
    pred = []
    correct = 0

    with torch.no_grad():
        seen_relation_ids = [rel2id[rel] for rel in seen_relations]
        for _, (_, labels, sentences, strings) in enumerate(data_loader):
            sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
            rep, _ = encoder(sentences)
            logits = model.get_mem_feature(rep)
            predicts = logits.max(dim=-1)[1].cpu()
            labels = torch.tensor([seen_relation_ids.index(i.item()) for i in labels]).long()
            correct += (predicts == labels).sum().item()
            predicts = predicts.tolist()
            labels = labels.tolist()
            gold.extend(labels)
            pred.extend(predicts)

    accuracy = correct / num
    micro_f1 = f1_score(gold, pred, average='micro')
    macro_f1 = f1_score(gold, pred, average='macro')
    print(f"{green_print}Accuracy: {accuracy * 100:.2f}%{default_print}")
    print(f"{green_print}Micro F1 Score: {micro_f1:.4f}{default_print}")
    print(f"{green_print}Macro F1 Score: {macro_f1:.4f}{default_print}")

    return correct / num


def Init_Training(config, model, sentence_encoder,train_set,experience_pool, rel2id,seen_relations,select):
    data_loader = get_data_loader(config, train_set, shuffle=True)
    model.train()
    sentence_encoder.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW([
        {'params': sentence_encoder.parameters(), 'lr': config.encoder_init_lr},
        {'params': model.parameters(), 'lr': config.classifier_lr}
    ], betas=(0.85, 0.99))
    seen_relation_ids = [rel2id[rel] for rel in seen_relations]
    for step, (_, labels, sentences, _) in enumerate(tqdm(data_loader)):
        model.zero_grad()
        sentence_encoder.zero_grad()
        sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
        rep,features = sentence_encoder(sentences)
        logits, _= model(rep)
        labels = torch.tensor([seen_relation_ids.index(i.item()) for i in labels]).long()

        labels = labels.to(config.device)
        max_label = labels.max().item()
        num_classes = logits.shape[1]
        if max_label >= num_classes:
            raise ValueError(f"标签值 {max_label} 超出模型类别数 {num_classes}")
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(sentence_encoder.parameters(), config.max_grad_norm)
        optimizer.step()
        if select:
            with torch.no_grad():
                experience_pool.add(sentences, labels, logits)
    return model,sentence_encoder,experience_pool


def get_multi_tea_datas(config, model,sentence_encoder, experiences_pool, train_set,rel2id,seen_relations):
    data_loader = get_data_loader(config, train_set, shuffle=True)
    model.eval()
    sentence_encoder.eval()
    seen_relation_ids = [rel2id[rel] for rel in seen_relations]

    with torch.no_grad():
        for step, (_, labels, sentences, _) in enumerate(data_loader):
            sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
            rep, _ = sentence_encoder(sentences)
            logits, _ = model(rep)
            labels = torch.tensor([seen_relation_ids.index(i.item()) for i in labels]).long()
            labels = labels.to(config.device)
            experiences_pool.add_multi_tea_datas(sentences, labels, logits, rep)
    return experiences_pool

def utilize_experience(config, experiences_pool, model,sentence_encoder):
    model.train()
    sentence_encoder.train()
    lossfn = nn.MultiMarginLoss(margin=config.margin_factor)#
    optimizer = optim.AdamW([
        {'params': sentence_encoder.parameters(), 'lr': config.encoder_lr},
        {'params': model.classifier.parameters(), 'lr': config.classifier_lr}
    ], betas=(0.85, 0.99))
    high_quality_experiences = experiences_pool.get_high_quality_experiences()
    for experience in high_quality_experiences:
        exp_sentences, labels, exp_logits, _ = experience
        model.zero_grad()
        sentence_encoder.zero_grad()
        rep,_ = sentence_encoder(exp_sentences)
        logits, _ = model(rep)
        labels = labels.cuda()
        soft_log_probs = F.log_softmax(logits / config.temperature, dim=1)
        soft_targets = F.softmax(exp_logits / config.temperature, dim=1)
        KD_loss = F.kl_div(soft_log_probs, soft_targets.detach(), reduction='batchmean') * (
                    config.temperature ** 2)
        CE_loss = F.cross_entropy(logits, labels)
        distillation_loss = config.gamma * KD_loss + (1 - config.gamma) * CE_loss
        loss =  distillation_loss + lossfn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(sentence_encoder.parameters(), config.max_grad_norm)
        optimizer.step()
    mse_loss = nn.MSELoss()
    for experience in experiences_pool.multi_tea_datas:
        exp_sentences, labels, exp_logits, exp_rep,_ = experience
        model.zero_grad()
        sentence_encoder.zero_grad()
        rep,_ = sentence_encoder(exp_sentences)
        logits, _ = model(rep)
        labels = labels.cuda()
        soft_log_probs = F.log_softmax(logits / config.temperature, dim=1)
        soft_targets = F.softmax(exp_logits / config.temperature, dim=1)
        KD_loss = F.kl_div(soft_log_probs, soft_targets.detach(), reduction='batchmean') * (
                    config.temperature ** 2)
        CE_loss = F.cross_entropy(logits, labels)
        distillation_loss = config.alpha * KD_loss + (1 - config.alpha) * CE_loss
        loss = distillation_loss + config.margin_weight*lossfn(logits, labels) + config.mse_weight*mse_loss(rep, exp_rep)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(sentence_encoder.parameters(), config.max_grad_norm)
        optimizer.step()
    return model,sentence_encoder

def Reply_Training(config, model, sentence_encoder,train_set, rel2id,seen_relations):
    data_loader = get_data_loader(config, train_set, shuffle=True)
    model.train()
    sentence_encoder.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW([
        {'params': sentence_encoder.parameters(), 'lr': config.encoder_lr},
        {'params': model.classifier.parameters(), 'lr': config.classifier_lr}
    ], betas=(0.85, 0.99))
    seen_relation_ids = [rel2id[rel] for rel in seen_relations]
    for step, (_, labels, sentences, _) in enumerate(tqdm(data_loader)):
        model.zero_grad()
        sentence_encoder.zero_grad()
        sentences = torch.stack([x.to(config.device) for x in sentences], dim=0)
        rep,features = sentence_encoder(sentences)
        logits, _ = model(rep)
        labels = torch.tensor([seen_relation_ids.index(i.item()) for i in labels]).long()
        labels = labels.to(config.device)
        ce_loss = criterion(logits, labels)
        con_loss = contrastive_loss(config, features, labels, model.prototypes)
        loss = config.reply_ratio*ce_loss + (1 - config.reply_ratio)*con_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(sentence_encoder.parameters(), config.max_grad_norm)
        optimizer.step()

    return model,sentence_encoder

if __name__ == '__main__':
    config = get_config()
    tuner_params = nni.get_next_parameter()
    config = merge_parameter(config, tuner_params)
    config.exp_name = f'{config.task_name}'
    if not os.path.exists(config.log_dir):
        os.mkdir(config.log_dir)
    if not os.path.exists(f'reps/{config.exp_name}'):
        os.mkdir(f'reps/{config.exp_name}')

    tokenizer = BertTokenizer.from_pretrained(config.bert_model_path,
                                              additional_special_tokens=["[E11]", "[E12]", "[E21]", "[E22]"])


    test_cur_record = []
    test_total_record = []
    pid2name = json.load(open('data/pid2name.json', 'r')) if config.task_name.lower() == 'fewrel' else {}
    start_time = time.time()
    for rounds in range(config.total_rounds):
        if not os.path.exists(f'reps/{config.exp_name}/{rounds}'):
            os.mkdir(f'reps/{config.exp_name}/{rounds}')

        test_cur = []
        test_total = []
        set_seed(config.seed + rounds * 100)
        sampler = data_sampler(config=config, seed=config.seed + rounds * 100, tokenizer=tokenizer)
        id2rel = sampler.id2rel
        rel2id = sampler.rel2id
        encoder = BertEncoder(config=config).to(config.device)
        init_model = ProtoSoftmaxLayer(config=config, num_classes=len(sampler.id2rel)).to(config.device)
        model = ProtoSoftmaxLayer(config=config, num_classes=len(sampler.id2rel)).to(config.device)

        experience_pool = Experience(config)
        memorized_samples = {}
        memorized_samples_count={}
        memorized_samples_count_r = {}
        memorized_data = []

        for task_id, (training_data, valid_data, test_data, current_relations, historic_test_data,seen_relations) in enumerate(sampler):
            train_data_for_initial = []
            for relation in current_relations:
                train_data_for_initial += training_data[relation]
            print(f"{yellow_print}Cycle Training and Reply task {task_id + 1}, relation set {current_relations}.{default_print}")
            select = False
            for epoch in range(config.epochs):
                if epoch == config.epochs - 1:
                    select = True
                init_model, encoder, experience_pool = Init_Training(config, init_model, encoder,train_data_for_initial, experience_pool, rel2id,
                                                                     seen_relations, select)

                for relation in current_relations:
                    memorized_samples[relation], memorized_samples_count[relation] = select_data(config, encoder,
                                                                                                 training_data[
                                                                                                     relation],config.memory_size)

                    if select:
                        memorized_samples_count_r[relation] = deepcopy(memorized_samples_count[relation])
                        memorized_samples_count_r[relation].append(np.float64(1.0 / config.memory_size))
                        memorized_samples_count_r[relation] = [x / (1 + np.float64(1.0 / config.memory_size)) for x in
                                                         memorized_samples_count_r[relation]]
                        experience_pool = get_multi_tea_datas(config, init_model,encoder,experience_pool , memorized_samples[relation],rel2id,seen_relations)
                mem_data = []
                mem_data_len = []
                for rel in memorized_samples:
                    mem_data += memorized_samples[rel]
                    mem_data_len.append(len(memorized_samples[rel]))
                protos4train = []
                for relation in seen_relations:
                    proto = get_proto(config, encoder, memorized_samples[relation], memorized_samples_count[relation])
                    proto = proto / proto.norm()
                    protos4train.append(proto)
                protos4train = torch.cat(protos4train, dim=0).detach()
                model.set_memorized_prototypes(protos4train)
                aug_mem_data = get_augmentative_data(config, mem_data, mem_data_len)
                model ,encoder= Reply_Training(config, model, encoder,aug_mem_data,rel2id,seen_relations)
                if select :
                    eliminate_experiences(config, experience_pool)
                model, encoder = utilize_experience(config, experience_pool, model, encoder)
            print(f"{yellow_print}[Evaluation] Task {task_id + 1} in progress{default_print}")
            protos4eval = []
            for relation in seen_relations:
                r = init_model.classifier.weight[rel2id[relation]].detach()
                proto = get_proto(config, encoder, memorized_samples[relation], memorized_samples_count_r[relation],r)
                proto = proto / proto.norm()
                protos4eval.append(proto)
            protos4eval = torch.cat(protos4eval, dim=0).detach()
            init_model.set_memorized_prototypes(protos4eval)
            protos4eval = []
            for relation in seen_relations:
                r = model.classifier.weight[rel2id[relation]].detach()
                proto = get_proto(config, encoder, memorized_samples[relation], memorized_samples_count_r[relation],r)
                proto = proto / proto.norm()
                protos4eval.append(proto)
            protos4eval = torch.cat(protos4eval, dim=0).detach()
            model.set_memorized_prototypes(protos4eval)
            test_data_1 = []
            for relation in current_relations:
                test_data_1 += test_data[relation]
            test_data_2 = []
            for relation in seen_relations:
                test_data_2 += historic_test_data[relation]
            cur_acc = evaluate(config, test_data_1, seen_relations, rel2id, model=init_model, encoder=encoder)
            total_acc = evaluate(config, test_data_2, seen_relations, rel2id, model=model, encoder=encoder)
            test_cur.append(cur_acc)
            test_total.append(total_acc)
            print(f"{blue_print}Restart Num: {rounds + 1}{default_print}")
            print(f"{blue_print}Task: {task_id + 1}{default_print}")
            print(f"{green_print}[Evaluation] Current Test Accuracy: {test_cur}{default_print}")
            print(f"{green_print}[Evaluation] History Test Accuracy: {test_total}{default_print}")
            torch.cuda.empty_cache()
        test_cur_record.append(test_cur)
        test_total_record.append(test_total)
        average_history_accuracy = sum(test_total) / len(test_total) if test_total else 0
        print(
            f"{green_print}[Evaluation] Average History Test Accuracy: {average_history_accuracy:.4f}{default_print}")
        nni.report_intermediate_result(average_history_accuracy)
    print(
        f"{yellow_print}==========================================================================================final result==========================================================================================================================================={default_print}")
    end_time = time.time()
    elapsed_time = end_time - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    test_cur_record = torch.tensor(test_cur_record)
    test_total_record = torch.tensor(test_total_record)
    test_cur_record = torch.mean(test_cur_record, dim=0).tolist()
    test_total_record = torch.mean(test_total_record, dim=0)
    final_average = torch.mean(test_total_record).item()
    print(f"{green_print}[Evaluation] Current Test Record Mean: {test_cur_record}{default_print}")
    print(f"{green_print}[Evaluation] All Test Records Mean: {test_total_record.tolist()}{default_print}")
    print(f'{green_print}Final average: {final_average}{default_print}')
    print(f"{green_print}运行时间：{minutes} 分 {seconds} 秒{default_print}")
    nni.report_final_result(final_average)
