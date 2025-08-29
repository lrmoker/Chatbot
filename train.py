# 导入必要的库
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import logging
import os
import json
from model.pre_process import Corpus
from model.model import Seq2Seq
import sys
import time
import argparse
import random
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from collections import defaultdict
from config import Config
from utils.memory_manager import memory_manager
from utils.training_utils import (
    EarlyStopping, LearningRateScheduler, OptimizerFactory,
    GradientClipper, ModelCheckpoint, TrainingMetrics, TrainingLogger,
    create_data_augmentation
)
from utils.evaluation import ModelEvaluator, TrainingVisualizer

# 确保必要的目录存在
os.makedirs('data', exist_ok=True)
os.makedirs('model', exist_ok=True)

# 设置日志格式
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/chatbot.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

def check_data_format(data):
    """检查数据格式是否正确"""
    if not isinstance(data, list):
        logging.error("数据格式错误：应为列表格式")
        return False
    
    if len(data) == 0:
        logging.error("数据为空")
        return False
    
    for item in data[:5]:  # 检查前5条数据
        if not isinstance(item, dict) or 'question' not in item or 'answer' not in item:
            logging.error("数据格式错误：每条数据应包含 'question' 和 'answer' 字段")
            return False
    
    return True

class ChatDataset(Dataset):
    def __init__(self, corpus, max_len=50):
        self.corpus = corpus
        self.max_len = max_len
        
    def __len__(self):
        return len(self.corpus.trainingSamples)
        
    def __getitem__(self, idx):
        sample = self.corpus.trainingSamples[idx]
        input_ids = sample[0][:self.max_len]
        target_ids = sample[1][:self.max_len]
        
        # 确保序列长度一致
        if len(input_ids) < self.max_len:
            input_ids = input_ids + [0] * (self.max_len - len(input_ids))
        if len(target_ids) < self.max_len:
            target_ids = target_ids + [0] * (self.max_len - len(target_ids))
            
        return {
            'input_ids': torch.tensor(input_ids),
            'target_ids': torch.tensor(target_ids)
        }

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# 数据预处理类
class Preprocessor:
    def __init__(self, min_freq=2, max_vocab_size=308):
        self.word2id = {'<PAD>': 0, '< SOS >': 1, '<EOS>': 2, '<UNK>': 3}
        self.id2word = {0: '<PAD>', 1: '< SOS >', 2: '<EOS>', 3: '<UNK>'}
        self.word_freq = {}
        self.min_freq = min_freq
        self.max_vocab_size = max_vocab_size
        
    def build_vocab(self, conversations):
        # 统计字符频率
        for conv in conversations:
            for text in [conv['question'], conv['answer']]:
                for char in text:
                    if char not in self.word_freq:
                        self.word_freq[char] = 0
                    self.word_freq[char] += 1
        
        # 按频率排序并限制词表大小
        sorted_words = sorted(self.word_freq.items(), key=lambda x: x[1], reverse=True)
        idx = len(self.word2id)
        for char, freq in sorted_words:
            if freq >= self.min_freq and char not in self.word2id:
                if idx >= self.max_vocab_size:
                    break
                self.word2id[char] = idx
                self.id2word[idx] = char
                idx += 1
    
    def text_to_ids(self, text):
        return [self.word2id.get(char, self.word2id['<UNK>']) for char in text]
    
    def save_vocab(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.word2id, f, ensure_ascii=False, indent=2)

# 改进的数据加载器
class EfficientDataLoader:
    def __init__(self, conversations, preprocessor, batch_size=32, max_length=50, device='cpu', shuffle=True):
        self.conversations = conversations
        self.preprocessor = preprocessor
        self.batch_size = batch_size
        self.max_length = max_length
        self.n_conversations = len(conversations)
        self.device = device
        self.shuffle = shuffle
        self.indices = list(range(self.n_conversations))
        if self.shuffle:
            random.shuffle(self.indices)
        self.idx = 0
    
    def __len__(self):
        """返回批次数"""
        return (self.n_conversations + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        self.idx = 0
        return self
    
    def __next__(self):
        if self.idx >= self.n_conversations:
            if self.shuffle:
                random.shuffle(self.indices)
            self.idx = 0
            raise StopIteration
        
        batch_input = []
        batch_target = []
        
        # 预分配列表大小以提高效率
        actual_batch_size = min(self.batch_size, self.n_conversations - self.idx)
        
        for _ in range(actual_batch_size):
            if self.idx >= self.n_conversations:
                break
                
            conv = self.conversations[self.indices[self.idx]]
            input_text = conv['question']
            target_text = conv['answer']
            
            # 优化：直接创建固定长度的序列
            input_ids = self._text_to_sequence(input_text, is_input=True)
            target_ids = self._text_to_sequence(target_text, is_input=False)
            
            batch_input.append(input_ids)
            batch_target.append(target_ids)
            
            self.idx += 1
            
        if not batch_input:
            raise StopIteration
            
        # 优化：直接在目标设备上创建张量
        return (torch.LongTensor(batch_input).to(self.device, non_blocking=True), 
                torch.LongTensor(batch_target).to(self.device, non_blocking=True))
    
    def _text_to_sequence(self, text, is_input=True):
        """将文本转换为固定长度的序列"""
        # 创建固定长度序列
        sequence = [0] * self.max_length  # 用PAD填充
        
        # 添加起始符
        sequence[0] = self.preprocessor.word2id['< SOS >']
        
        # 转换文本
        text_ids = self.preprocessor.text_to_ids(text)
        
        # 计算可用长度（预留结束符位置）
        available_length = self.max_length - 2  # SOS + EOS
        if len(text_ids) > available_length:
            text_ids = text_ids[:available_length]
        
        # 填入文本ID
        for i, token_id in enumerate(text_ids, 1):
            sequence[i] = token_id
        
        # 添加结束符
        sequence[len(text_ids) + 1] = self.preprocessor.word2id['<EOS>']
        
        return sequence

def load_json_conversations(file_path):
    """加载JSON格式的对话数据"""
    try:
        logging.info(f"正在加载文件: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # 记录数据格式信息
            logging.info(f"数据格式: {type(data)}")
            if isinstance(data, dict):
                logging.info(f"字典键: {list(data.keys())}")
            elif isinstance(data, list):
                logging.info(f"列表长度: {len(data)}")
                if len(data) > 0:
                    logging.info(f"第一个元素类型: {type(data[0])}")
                    if isinstance(data[0], dict):
                        logging.info(f"第一个元素的键: {list(data[0].keys())}")
            
            # 处理列表中的列表格式（每个内部列表包含对话）
            if isinstance(data, list):
                conversations = []
                for dialog in data:
                    if isinstance(dialog, list) and len(dialog) >= 2:
                        # 将对话中的每对相邻语句作为问答对
                        for i in range(len(dialog) - 1):
                            conversations.append({
                                'question': dialog[i],
                                'answer': dialog[i + 1]
                            })
                logging.info(f"从对话列表格式加载了 {len(conversations)} 条对话")
                return conversations
            
            # 处理字典格式（包含conversations字段）
            elif isinstance(data, dict) and 'conversations' in data:
                conversations = []
                for conv in data['conversations']:
                    if 'input' in conv and 'output' in conv:
                        conversations.append({
                            'question': conv['input'],
                            'answer': conv['output']
                        })
                logging.info(f"从字典格式加载了 {len(conversations)} 条对话")
                return conversations
            
            logging.error(f"数据格式错误：{file_path} 中的数据格式不支持")
            return []
            
    except json.JSONDecodeError as e:
        logging.error(f"JSON解析错误：{str(e)}")
        return []
    except FileNotFoundError:
        logging.error(f"文件不存在：{file_path}")
        return []
    except Exception as e:
        logging.error(f"加载文件 {file_path} 时出错: {str(e)}")
        return []

def calculate_metrics(predictions, targets, ignore_index=0):
    """计算评估指标"""
    # 过滤掉padding token
    mask = targets != ignore_index
    predictions = predictions[mask]
    targets = targets[mask]
    
    if len(targets) == 0:
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0
        }
    
    # 计算准确率
    accuracy = (predictions == targets).float().mean().item()
    
    # 计算精确率、召回率和F1分数
    true_positives = ((predictions == targets) & (predictions != ignore_index)).sum().item()
    predicted_positives = (predictions != ignore_index).sum().item()
    actual_positives = (targets != ignore_index).sum().item()
    
    precision = true_positives / predicted_positives if predicted_positives > 0 else 0.0
    recall = true_positives / actual_positives if actual_positives > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def save_epoch_metrics(metrics, epoch, total_epochs, phase, device):
    """保存每个epoch结束时的指标到日志文件"""
    log_file = "data/epoch_metrics.log"
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "="*80 + "\n")
        f.write(f"Epoch时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"{phase} Epoch: {epoch + 1}/{total_epochs}\n")
        f.write("-"*80 + "\n")
        f.write(f"{'指标':<10} {'值':<15}\n")
        f.write("-"*80 + "\n")
        f.write(f"{'损失':<10} {metrics['loss']:<15.4f}\n")
        f.write(f"{'准确率':<10} {metrics['accuracy']:<15.4f}\n")
        f.write(f"{'精确率':<10} {metrics['precision']:<15.4f}\n")
        f.write(f"{'召回率':<10} {metrics['recall']:<15.4f}\n")
        f.write(f"{'F1分数':<10} {metrics['f1']:<15.4f}\n")
        if device.type == 'cuda':
            memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
            memory_cached = torch.cuda.memory_reserved(device) / 1024**3
            f.write("-"*80 + "\n")
            f.write(f"GPU内存使用: {memory_allocated:.2f}GB / {memory_cached:.2f}GB\n")
        f.write("="*80 + "\n\n")

def train_epoch(model, train_loader, optimizer, criterion, device, scaler=None, 
               gradient_clipper=None, epoch=0, training_logger=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    metrics = defaultdict(float)
    num_batches = len(train_loader)
    
    if training_logger:
        training_logger.log_epoch_start(epoch, -1)  # total_epochs 将在外部设置
    
    for batch_idx, (input_seq, target_seq) in enumerate(train_loader):
        optimizer.zero_grad()
        
        # 数据增强（训练时）
        if hasattr(train_loader, 'augment_data') and train_loader.augment_data:
            # 这里可以添加更复杂的数据增强逻辑
            pass
        
        # 混合精度训练
        if scaler is not None:
            with torch.cuda.amp.autocast():
                output = model(input_seq, target_seq)
                loss = criterion(output.view(-1, output.size(-1)), target_seq.view(-1))
            
            scaler.scale(loss).backward()
            
            # 梯度裁剪
            if gradient_clipper:
                scaler.unscale_(optimizer)
                grad_norm = gradient_clipper.clip(model)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(input_seq, target_seq)
            loss = criterion(output.view(-1, output.size(-1)), target_seq.view(-1))
            loss.backward()
            
            # 梯度裁剪
            if gradient_clipper:
                grad_norm = gradient_clipper.clip(model)
            
            optimizer.step()
        
        total_loss += loss.item()
        
        # 计算批次指标
        with torch.no_grad():
            predictions = output.argmax(dim=-1)
            batch_metrics = calculate_metrics(predictions, target_seq)
            for metric, value in batch_metrics.items():
                metrics[metric] += value
        
        # 记录批次进度
        if training_logger and (batch_idx + 1) % training_logger.log_interval == 0:
            current_metrics = {'loss': total_loss / (batch_idx + 1)}
            training_logger.log_batch_metrics(epoch, batch_idx, num_batches, current_metrics, 'train')
    
    # 计算平均指标
    avg_loss = total_loss / num_batches
    avg_metrics = {metric: value / num_batches for metric, value in metrics.items()}
    avg_metrics['loss'] = avg_loss
    
    return avg_metrics

def validate_epoch(model, val_loader, criterion, device, scaler=None, 
                  epoch=0, training_logger=None):
    """验证一个epoch"""
    model.eval()
    total_loss = 0
    metrics = defaultdict(float)
    num_batches = len(val_loader)
    
    with torch.no_grad():
        for batch_idx, (input_seq, target_seq) in enumerate(val_loader):
            # 混合精度推理
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    output = model(input_seq, target_seq)
                    loss = criterion(output.view(-1, output.size(-1)), target_seq.view(-1))
            else:
                output = model(input_seq, target_seq)
                loss = criterion(output.view(-1, output.size(-1)), target_seq.view(-1))
            
            total_loss += loss.item()
            
            # 计算指标
            predictions = output.argmax(dim=-1)
            batch_metrics = calculate_metrics(predictions, target_seq)
            for metric, value in batch_metrics.items():
                metrics[metric] += value
            
            # 记录批次进度
            if training_logger and (batch_idx + 1) % training_logger.log_interval == 0:
                current_metrics = {'loss': total_loss / (batch_idx + 1)}
                training_logger.log_batch_metrics(epoch, batch_idx, num_batches, current_metrics, 'val')
    
    # 计算平均指标
    avg_loss = total_loss / num_batches
    avg_metrics = {metric: value / num_batches for metric, value in metrics.items()}
    avg_metrics['loss'] = avg_loss
    
    return avg_metrics

def plot_training_metrics(metrics_history, save_path):
    """绘制训练指标图表"""
    plt.figure(figsize=(15, 10))
    
    # 绘制损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(metrics_history['train_loss'], label='Training Loss')
    plt.plot(metrics_history['val_loss'], label='Validation Loss')
    plt.title('Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # 绘制准确率曲线
    plt.subplot(2, 2, 2)
    plt.plot(metrics_history['train_accuracy'], label='Training Accuracy')
    plt.plot(metrics_history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # 绘制F1分数曲线
    plt.subplot(2, 2, 3)
    plt.plot(metrics_history['train_f1'], label='Training F1')
    plt.plot(metrics_history['val_f1'], label='Validation F1')
    plt.title('F1 Score Curves')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()
    
    # 绘制精确率和召回率曲线
    plt.subplot(2, 2, 4)
    plt.plot(metrics_history['train_precision'], label='Training Precision')
    plt.plot(metrics_history['train_recall'], label='Training Recall')
    plt.plot(metrics_history['val_precision'], label='Validation Precision')
    plt.plot(metrics_history['val_recall'], label='Validation Recall')
    plt.title('Precision and Recall Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def train_model(train_data, val_data, model_path, vocab_path, device='cpu', 
             batch_size=32, epochs=10, learning_rate=0.001, scaler=None,
             optimizer_type='adamw', scheduler_type='cosine', use_early_stopping=True):
    """
    Train the model using the provided data
    """
    # 设置设备和内存优化
    if device == 'cuda' and torch.cuda.is_available():
        memory_manager.optimize_for_training()
        memory_manager.log_memory_usage()
    else:
        device = 'cpu'
        logging.info('Using CPU for training')

    # 创建预处理器
    preprocessor = Preprocessor()
    preprocessor.build_vocab(train_data)
    preprocessor.save_vocab(vocab_path)
    
    # 创建高效数据加载器
    train_loader = EfficientDataLoader(
        conversations=train_data,
        preprocessor=preprocessor,
        batch_size=batch_size,
        max_length=50,
        device=device,
        shuffle=True
    )
    
    val_loader = EfficientDataLoader(
        conversations=val_data,
        preprocessor=preprocessor,
        batch_size=batch_size,
        max_length=50,
        device=device,
        shuffle=False
    )
    
    vocab_size = len(preprocessor.word2id)
    logging.info(f'Vocabulary size: {vocab_size}')

    # 初始化模型、损失函数和优化器
    model = Seq2Seq(
        dataClass=preprocessor,
        featureSize=Config.FEATURE_SIZE,
        hiddenSize=Config.HIDDEN_SIZE,
        numLayers=Config.NUM_LAYERS,
        dropout=Config.DROPOUT,
        modelType='cnn'
    ).to(device)
    
    # 损失函数（带标签平滑）
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    
    # 优化器
    optimizer = OptimizerFactory.get_optimizer(
        model.parameters(), 
        optimizer_type=optimizer_type,
        lr=learning_rate,
        weight_decay=0.01
    )
    
    # 学习率调度器
    total_steps = epochs * len(train_loader)
    scheduler = LearningRateScheduler.get_scheduler(
        optimizer, 
        scheduler_type=scheduler_type,
        T_max=epochs,
        total_steps=total_steps,
        warmup_steps=int(total_steps * 0.1)
    )
    
    # 训练工具
    early_stopping = EarlyStopping(patience=10, min_delta=0.001) if use_early_stopping else None
    gradient_clipper = GradientClipper(clip_type='norm', clip_value=1.0)
    checkpoint_manager = ModelCheckpoint(checkpoint_dir='checkpoints')
    training_metrics = TrainingMetrics()
    training_logger = TrainingLogger(log_dir='logs')
    
    # 尝试加载检查点
    start_epoch, loaded_metrics = checkpoint_manager.load_checkpoint(model, optimizer, scheduler)
    if loaded_metrics:
        training_metrics.history.update(loaded_metrics)
        logging.info(f"从epoch {start_epoch}继续训练")
    
    # 训练循环
    best_val_loss = float('inf')
    training_start_time = time.time()
    
    try:
        for epoch in range(start_epoch, epochs):
            epoch_start_time = time.time()
            logging.info(f'\nEpoch {epoch+1}/{epochs}')
            
            # 训练阶段
            train_metrics = train_epoch(
                model, train_loader, optimizer, criterion, device, scaler,
                gradient_clipper, epoch, training_logger
            )
            training_metrics.update('train', train_metrics)
            
            # 验证阶段
            val_metrics = validate_epoch(
                model, val_loader, criterion, device, scaler, epoch, training_logger
            )
            training_metrics.update('val', val_metrics)
            
            # 更新学习率
            if scheduler:
                if scheduler_type == 'reduce_on_plateau':
                    scheduler.step(val_metrics['loss'])
                else:
                    scheduler.step()
            
            current_lr = optimizer.param_groups[0]['lr']
            
            # 记录epoch指标
            training_logger.log_epoch_metrics(epoch, train_metrics, val_metrics, current_lr)
            
            # 保存检查点
            is_best = checkpoint_manager.should_save(val_metrics['loss'])
            checkpoint_manager.save_checkpoint(
                model, optimizer, scheduler, epoch, dict(training_metrics.history), is_best
            )
            
            # 早停检查
            if early_stopping and early_stopping(val_metrics['loss'], model):
                logging.info(f"早停触发，在epoch {epoch+1}停止训练")
                break
            
            # 内存管理
            if device == 'cuda':
                memory_manager.clear_gpu_cache()
                if not memory_manager.check_memory_usage():
                    logging.warning("内存使用率过高，建议减少batch_size")
            
            epoch_time = time.time() - epoch_start_time
            logging.info(f"Epoch {epoch+1} 用时: {epoch_time:.2f}秒")
    
    except KeyboardInterrupt:
        logging.info('Training interrupted by user')
        
    # 训练完成
    total_training_time = time.time() - training_start_time
    best_metrics = {'val_loss': checkpoint_manager.best_value}
    training_logger.log_training_complete(total_training_time, best_metrics)
    
    # 保存训练指标
    metrics_file = os.path.join('checkpoints', 'training_metrics.json')
    training_metrics.save_to_file(metrics_file)
    
    # 绘制并保存训练指标
    plot_training_metrics(dict(training_metrics.history), os.path.join(os.path.dirname(model_path), 'training_metrics.png'))
    
    # 生成高级可视化图表
    TrainingVisualizer.plot_advanced_metrics(dict(training_metrics.history), os.path.join(os.path.dirname(model_path), 'advanced_training_metrics.png'))
    
    return model, dict(training_metrics.history)

def main():
    # 设置参数
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"使用设备: {device}")
    
    if torch.cuda.is_available():
        # 使用内存管理器初始化
        memory_manager.optimize_for_training()
        memory_manager.log_memory_usage()
        
        # 启用自动混合精度训练
        scaler = torch.cuda.amp.GradScaler()
        logging.info("启用自动混合精度训练")
    else:
        scaler = None
    
    # 使用配置文件参数
    batch_size = Config.BATCH_SIZE
    epochs = Config.EPOCHS
    learning_rate = Config.LEARNING_RATE
    feature_size = Config.FEATURE_SIZE
    hidden_size = Config.HIDDEN_SIZE
    num_layers = Config.NUM_LAYERS
    dropout = Config.DROPOUT
    max_length = Config.MAX_LENGTH
    
    # 记录训练参数
    logging.info("训练参数配置:")
    logging.info(f"批大小: {batch_size}")
    logging.info(f"训练轮数: {epochs}")
    logging.info(f"学习率: {learning_rate}")
    logging.info(f"特征维度: {feature_size}")
    logging.info(f"隐藏层维度: {hidden_size}")
    logging.info(f"层数: {num_layers}")
    logging.info(f"Dropout率: {dropout}")
    logging.info(f"最大序列长度: {max_length}")
    
    # 设置随机种子
    set_seed(42)
    logging.info("随机种子已设置为42")
    
    # 加载数据
    logging.info("开始加载训练数据...")
    train_data = load_json_conversations(Config.TRAIN_DATA_PATH or 'data/LCCC-base_train.json')
    if not train_data:
        logging.error("无法加载训练数据，程序退出")
        return
    logging.info(f"成功加载训练数据，共 {len(train_data)} 条对话")
    
    logging.info("开始加载验证数据...")
    val_data = load_json_conversations(Config.TEST_DATA_PATH or 'data/LCCC-base_test.json')
    if not val_data:
        logging.error("无法加载验证数据，程序退出")
        return
    logging.info(f"成功加载验证数据，共 {len(val_data)} 条对话")
    
    # 训练模型
    logging.info("开始训练模型...")
    model, history = train_model(
        train_data=train_data,
        val_data=val_data,
        model_path='checkpoints/best_model.pth',
        vocab_path='checkpoints/vocab.json',
        batch_size=batch_size,
        epochs=epochs,
        learning_rate=learning_rate,
        device=device,
        scaler=scaler,
        optimizer_type='adamw',
        scheduler_type='cosine',
        use_early_stopping=True
    )
    logging.info("模型训练完成！")
    
    # 训练完成后的评估
    if model and history:
        logging.info("开始最终模型评估...")
        
        # 重新创建验证加载器用于评估
        val_loader_eval = EfficientDataLoader(
            conversations=val_data,
            preprocessor=preprocessor,
            batch_size=batch_size,
            max_length=50,
            device=device,
            shuffle=False
        )
        
        # 验证集性能评估
        final_val_metrics = validate_epoch(model, val_loader_eval, criterion, device, scaler)
        logging.info(f"最终验证指标: {final_val_metrics}")
        
        # 模型质量评估
        try:
            evaluator = ModelEvaluator(model, device, Config.VOCAB_PATH)
            evaluation_report = evaluator.generate_evaluation_report(val_data, 'evaluation_results')
            logging.info(f"模型质量评估完成: {evaluation_report.get('quality_metrics', {})}")
        except Exception as e:
            logging.warning(f"模型质量评估失败: {e}")

if __name__ == "__main__":
    main()

# 安全地显示GPU信息
if torch.cuda.is_available():
    try:
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"无法获取GPU信息: {e}")
else:
    print("未检测到CUDA设备，使用CPU模式") 