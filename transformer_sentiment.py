# ==============================================================================
# Transformer情感分析 - 三模型对比实验
# ==============================================================================
# 【项目简介】
# 基于任务3的LSTM情感分析项目，将核心架构迁移至Transformer，
# 并进行系统性性能优化，最终完成三模型对比实验：
#   1. Original LSTM —— 原始LSTM基线模型
#   2. Improved LSTM —— 改良BiLSTM模型
#   3. Transformer  —— 基于自注意力机制的Transformer模型
#
# 【数据集】Sentiment140 —— 160万条Twitter推文，标签为0(负面)或4(正面)
#
# 【Transformer改良要点】
#   - 多头自注意力机制替代RNN序列建模
#   - 正弦位置编码注入序列位置信息
#   - 堆叠编码器层提取深层语义特征
#   - 性能优化：混合精度训练、Warmup学习率调度、标签平滑
# ==============================================================================


# ======================== 第0步：导入工具包 ========================

import warnings
warnings.filterwarnings("ignore")  # 忽略所有警告信息，避免输出被警告干扰（如版本兼容性提示等）

import os  # 操作系统接口模块，用于文件路径处理和目录创建等操作
import time  # 时间模块，用于记录训练耗时以评估模型效率
import json  # JSON格式处理模块，用于保存和加载训练历史及对比结果数据
import math  # 数学函数模块，提供sin/cos/log等数学运算（位置编码公式需要）
import pandas as pd  # 数据分析库，用于高效读取和处理CSV格式的数据集文件
import numpy as np  # 数值计算库，用于数组操作和GloVe词向量的数值处理
import matplotlib.pyplot as plt  # 绑图库，用于生成训练曲线、柱状图等可视化图表
from collections import Counter  # 计数器类，用于统计词频以构建高频词汇表

import torch  # PyTorch深度学习框架主模块，提供张量计算和自动求导功能
import torch.nn as nn  # 神经网络模块，包含各种层（Embedding/LSTM/Linear等）的定义
from torch import optim  # 优化器模块，提供Adam/SGD等参数优化算法
from torch.utils.data import Dataset, DataLoader  # 数据工具：Dataset定义数据集格式，DataLoader实现批量加载和打乱

# 混合精度训练所需
from torch.cuda.amp import autocast, GradScaler  # 自动混合精度训练组件：autocast自动切换精度，GradScaler管理梯度缩放

# 设置matplotlib的中文字体，确保图表中的中文标签能正确显示而不显示为方块
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 按优先级设置中文字体列表
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示为乱码的问题，使用ASCII减号代替Unicode负号


# ======================== 全局配置 ========================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 检测并选择计算设备：优先使用GPU(cuda)，否则降级到CPU
print(f"使用设备: {DEVICE}")  # 打印当前使用的设备名称，便于用户确认是否成功启用GPU加速

# 超参数配置字典——集中管理所有可调参数，便于统一修改和传递给各函数
CONFIG = {
    'vocab_size': 20000,        # 词汇表大小：保留出现频率最高的20000个词+2个特殊token(pad/unk)
    'embedding_dim': 300,       # 词嵌入维度（与GloVe预训练向量维度一致，确保兼容）
    'max_seq_len': 50,          # 最大序列长度：超过此长度的句子将被截断，不足的用pad填充
    'batch_size': 128,          # 批大小：每次前向传播处理的样本数量，影响显存占用和训练速度
    'epochs': 20,               # 训练轮数：遍历整个训练集的次数（Transformer通常需要更多轮次才能充分收敛）
    'learning_rate': 0.001,     # 初始学习率：控制每步参数更新的幅度（LSTM使用的默认学习率）
    'max_samples': 200000,      # 最大使用样本数：从160万条原始数据中采样20万条用于快速验证
    'glove_path': './data/glove.6B.300d.txt',  # GloVe预训练词向量文件路径（6B语料库的300维向量）
    'train_data_path': './data/train-processed.csv',  # 预处理后的训练数据CSV文件路径
    'raw_data_path': './data/training.1600000.processed.noemoticon.csv',  # 原始Sentiment140数据集路径
    'output_dir': './results',  # 输出目录：存放模型权重、训练历史、可视化图表等结果文件

    # Transformer专用超参数
    'transformer_d_model': 256,       # Transformer模型内部维度：所有子层的输入输出维度必须一致（需被nhead整除）
    'transformer_nhead': 8,           # 多头注意力的头数：将d_model=256分成8个64维子空间并行计算注意力
    'transformer_num_layers': 4,      # 编码器层数：堆叠4层TransformerEncoderLayer以提取更深层的语义表示
    'transformer_dim_feedforward': 512, # 前馈网络中间层维度：位置级前馈网络的隐藏层大小（通常是d_model的2~4倍）
    'transformer_dropout': 0.3,       # Transformer的Dropout率（比LSTM更高，因为Transformer参数量更大更容易过拟合）

    # 优化策略超参数
    'label_smoothing': 0.05,          # 标签平滑系数：将硬标签[1,0]软化为[0.95,0.05]，防止模型对训练集过度拟合
    'warmup_steps': 750,              # 学习率预热步数：约3个epoch的训练步数，让学习率从0线性增长到峰值
    'transformer_lr': 3e-4,           # Transformer峰值学习率（比LSTM低一个量级，因为AdamW+大batch下需要较小学习率保持稳定）
    'use_amp': True,                  # 是否使用混合精度训练：利用Tensor Core加速FP16计算，减少显存占用并提升速度
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)  # 创建输出目录（如果不存在），exist_ok避免目录已存在时报错


# ==============================================================================
# 第一部分：数据预处理（复用LSTM实验的代码）
# ==============================================================================

def prepare_train_data(raw_path, save_path):
    """
    读取原始数据，处理标签并保存为训练格式
    将标签从0(负面)/4(正面)转换为0/1标准二分类格式
    """
    if os.path.exists(save_path):  # 检查预处理后的数据文件是否已存在，避免重复处理浪费时间
        print(f"训练数据已存在: {save_path}")  # 打印提示信息告知用户直接使用已有缓存文件
        return  # 直接返回，跳过后续的数据读取和转换操作

    print("正在处理原始数据...")  # 提示用户正在进行耗时的数据预处理操作
    dataset = pd.read_csv(raw_path, encoding="ISO-8859-1", engine='python', header=None)  # 用pandas读取CSV文件；ISO-8859-1编码支持Twitter的特殊字符；header=None表示无表头行
    dataset['sentiment_category'] = dataset[0].astype('category')  # 将第0列（原始标签）转为分类类型，以便后续进行类别编码
    dataset['sentiment'] = dataset['sentiment_category'].cat.codes  # 将类别转换为数字代码：0→0(负面), 4→1(正面)，得到标准二分类标签
    dataset.to_csv(save_path, header=None, index=None)  # 将处理后的数据保存为CSV文件，方便下次直接加载
    print(f"训练数据已保存: {save_path}")  # 确认预处理完成并告知保存位置


def build_vocab(texts, max_size=20000):
    """
    根据文本构建词汇表，保留前max_size-2个高频词
    索引0为<pad>，索引1为<unk>
    """
    counter = Counter()  # 创建计数器对象，用于统计每个单词在语料中出现的频率
    for text in texts:  # 遍历每一行文本数据
        counter.update(text.split())  # 将文本按空格分割成单词列表，更新计数器中各词的频次

    word2idx = {'<pad>': 0, '<unk>': 1}  # 初始化词典：先添加两个特殊token——<pad>(填充符，索引0)用于补齐短句子；<unk>(未知词，索引1)处理不在词汇表中的词
    for word, _ in counter.most_common(max_size - 2):  # 取出现频率最高的(max_size-2)个词（减去已占用的两个特殊token位置）
        word2idx[word] = len(word2idx)  # 为每个高频词分配递增的整数索引，作为模型输入时该词对应的数字ID

    idx2word = {idx: word for word, idx in word2idx.items()}  # 构建反向映射字典：通过数字索引查找到对应的单词（用于解码和调试）
    return word2idx, idx2word  # 返回正向词典(词→索引)和反向词典(索引→词)


def load_glove_embeddings(glove_path, word2idx, embedding_dim=300):
    """
    加载GloVe预训练词向量并构建词嵌入矩阵
    对GloVe中存在的词直接使用其向量，否则随机初始化
    """
    print("正在加载GloVe词向量...")  # 提示用户开始加载大型词向量文件（可能需要几秒到十几秒）
    glove_embeddings = {}  # 创建空字典，用于存储从文件中读取的"单词→词向量"映射关系

    if not os.path.exists(glove_path):  # 检查GloVe文件是否存在（需要提前下载约800MB的glove.6B.300d.txt）
        print(f"警告: GloVe文件不存在({glove_path})，将使用随机初始化词向量")  # 发出警告：没有预训练向量则模型需要从头学习语义表示
        return None  # 返回None表示未加载成功，后续会用随机初始化替代

    with open(glove_path, 'r', encoding='utf-8') as f:  # 以只读模式打开GloVe文件（UTF-8编码支持多语言字符）
        for line in f:  # 逐行读取文件内容（每行格式为："word v1 v2 ... v300"，即单词后跟300个浮点数）
            values = line.split()  # 将一行按空格分割成字符串列表：第一个元素是单词，后面是向量各维度的值
            word = values[0]  # 提取该行的单词（如 "the"、"good" 等）
            vector = np.asarray(values[1:], dtype='float32')  # 将剩余的300个字符串转换为32位浮点型numpy数组作为词向量
            if len(vector) == embedding_dim:  # 验证向量维度是否匹配（过滤掉可能的异常行或不同版本的GloVe向量）
                glove_embeddings[word] = vector  # 将有效词向量存入字典，键为单词，值为300维numpy数组

    vocab_size = len(word2idx)  # 获取词汇表总大小（包括<pad>和<unk>两个特殊token在内）
    embedding_matrix = np.zeros((vocab_size, embedding_dim))  # 创建全零矩阵：(vocab_size × embedding_dim)，每个词对应一行300维向量

    found_count = 0  # 计数器：记录成功从GloVe中找到预训练向量的单词数量
    for word, idx in word2idx.items():  # 遍历词汇表中的每个单词及其对应的索引
        if word in glove_embeddings:  # 如果该词存在于GloVe预训练向量中
            embedding_matrix[idx] = glove_embeddings[word]  # 将GloVe向量复制到嵌入矩阵的对应行（该词获得有意义的语义表示）
            found_count += 1  # 成功匹配计数加一
        elif word == '<pad>':  # 特殊处理填充token
            embedding_matrix[idx] = np.zeros(embedding_dim)  # <pad>保持全零向量（padding位置不应携带任何语义信息）
        else:
            embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))  # 未命中词（含<unk>）用高斯随机分布初始化（scale=0.6是经验值，使初始范数接近GloVe）

    print(f"GloVe词向量加载完成: {found_count}/{vocab_size} 个词找到了预训练向量 "
          f"({100*found_count/vocab_size:.1f}%)")  # 打印覆盖率统计：覆盖率越高说明模型能利用更多先验知识
    return embedding_matrix  # 返回构建好的嵌入矩阵，形状为(vocab_size, 300)


class SentimentDataset(Dataset):
    """
    情感分析数据集：将文本字符串转为数字索引序列
    对过长句子截断，过短句子用<pad>补齐
    """

    def __init__(self, texts, labels, word2idx, max_seq_len=50):
        """初始化数据集"""
        self.texts = texts  # 存储文本列表（每个元素是一句Twitter推文字符串）
        self.labels = labels  # 存储标签列表（每个元素是0或1，分别代表负面和正面情感）
        self.word2idx = word2idx  # 存储词汇表字典（词→索引的映射关系）
        self.max_seq_len = max_seq_len  # 存储最大序列长度，用于后续的截断和填充操作

    def __len__(self):
        """返回数据集中的样本总数（PyTorch Dataset协议要求的接口方法）"""
        return len(self.texts)  # 直接返回texts列表的长度，即有多少条样本数据

    def __getitem__(self, idx):
        """
        根据索引获取单个样本（PyTorch Dataset核心方法，DataLoader调用此方法批量加载数据）

        Args:
            idx: 样本索引值（0到len(texts)-1之间的整数）

        Returns:
            indices: 转换后的数字索引序列张量，形状为(max_seq_len,)
            label: 标签张量，标量形式
        """
        text = self.texts[idx]  # 根据索引取出第idx条原始文本（如 "i love this movie very much"）
        label = self.labels[idx]  # 取出对应的情感标签（0=负面 或 1=正面）

        indices = []  # 创建空列表，用于存储逐词转换后的数字索引序列
        for word in text.split():  # 将文本按空格分割成单词列表并逐一处理
            if word in self.word2idx:  # 判断当前单词是否在词汇表中（是否属于高频词）
                indices.append(self.word2idx[word])  # 在词汇表中：将该词对应的数字索引追加到序列末尾
            else:
                indices.append(self.word2idx['<unk>'])  # 不在词汇表中：使用未知词标记<unk>的索引(1)替代，避免OOV错误

        if len(indices) > self.max_seq_len:  # 检查转换后的序列长度是否超过设定的最大长度限制
            indices = indices[:self.max_seq_len]  # 截断：只保留前max_seq_len个词（舍弃尾部信息，因为重要信息常出现在开头）
        else:
            # 填充：在序列末尾补充<pad>标记，直到达到固定长度max_seq_len（保证同一批次内所有样本长度相同）
            indices = indices + [self.word2idx['<pad>']] * (self.max_seq_len - len(indices))

        return torch.LongTensor(indices), torch.LongTensor([label])[0]  # 将Python列表转为PyTorch长整型张量返回；label用[0]取标量


def collate_fn(batch):
    """
    自定义批处理函数，按序列长度降序排列

    PyTorch DataLoader默认简单堆叠张量。自定义collate_fn可以在批量组装时
    进行额外预处理，如排序（有利于RNN的pack_padded_sequence优化）、动态padding等。

    Args:
        batch: DataLoaders采样得到的样本列表，每个元素是(indices_tensor, label_tensor)元组

    Returns:
        texts: 排序后堆叠的张量，形状为(batch_size, seq_len)
        labels: 对应的标签张量，形状为(batch_size,)
    """
    batch.sort(key=lambda x: len(x[0]), reverse=True)  # 按每个样本的实际序列长度（非padding部分）降序排列，长的排前面
    texts, labels = zip(*batch)  # 解压元组列表：将所有样本的indices分离为texts元组，labels分离为labels元组
    texts = torch.stack(texts)  # 将texts元组沿新维度(第0轴)堆叠成(batch_size, seq_len)形状的张量
    labels = torch.stack(labels)  # 同样将labels堆叠成(batch_size,)形状的一维张量
    return texts, labels  # 返回整理好的批次数据供模型使用


def load_data(config):
    """
    加载并划分数据集，构建词汇表和DataLoader

    完整的数据流水线：
    1. 预处理原始数据（标签转换 + CSV保存）
    2. 读取数据并进行分层采样（可选）
    3. 按8:1:1比例划分训练/验证/测试集
    4. 构建词汇表并加载GloVe词向量
    5. 封装为PyTorch DataSet和DataLoader

    Returns:
        train_loader: 训练集DataLoader（shuffle=True，每轮顺序随机）
        val_loader: 验证集DataLoader（shuffle=False，顺序不变）
        test_loader: 测试集DataLoader（shuffle=False，顺序不变）
        word2idx: 词汇表字典
        idx2word: 反向词汇表字典
        embedding_matrix: GloVe嵌入矩阵
    """
    prepare_train_data(config['raw_data_path'], config['train_data_path'])  # 第一步：执行原始数据预处理（若已完成则自动跳过）

    print("正在读取训练数据...")  # 提示用户开始读取数据文件
    df = pd.read_csv(config['train_data_path'], header=None)  # 用pandas读取预处理后的CSV文件；header=None表示无列名

    texts = df[5].astype(str).tolist()  # 提取第6列（索引5）作为文本数据，转为字符串列表（Sentiment140的第6列是推文内容）
    labels = df[7].astype(int).tolist()  # 提取第8列（索引7）作为标签数据，转为整数列表（经过预处理后已经是0/1格式）

    if config.get('max_samples') and len(texts) > config['max_samples']:  # 如果配置了最大样本数且实际数据量超过限制
        print(f"数据量过大({len(texts)}条)，采样{config['max_samples']}条用于训练")  # 打印采样提示信息
        from sklearn.model_selection import train_test_split  # 导入sklearn的数据划分工具函数
        # 使用分层抽样（stratify）确保采样前后正负面样本比例一致，避免数据不平衡问题
        texts, _, labels, _ = train_test_split(
            texts, labels, train_size=config['max_samples'],  # 从原数据中抽取指定数量的样本作为训练子集
            random_state=42, stratify=labels                  # 固定随机种子42保证结果可复现；stratify保持类别分布
        )

    from sklearn.model_selection import train_test_split  # 再次导入（若上面分支未执行则需要导入；重复导入无副作用）

    # 第一次划分：将全部数据按8:2分为训练集和临时集合（temp包含验证+测试）
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels  # 20%划入临时集；分层抽样保持正负面比例
    )
    # 第二次划分：将临时集按1:1平分为验证集和测试集（各占总数据的10%）
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels  # 50%划入测试集；同样使用分层抽样
    )

    print(f"数据划分完成: 训练集{len(train_texts)}, 验证集{len(val_texts)}, 测试集{len(test_texts)}")  # 打印最终划分结果统计

    word2idx, idx2word = build_vocab(train_texts, max_size=config['vocab_size'])  # 仅基于训练集构建词汇表（防止数据泄露：验证/测试集的词不应影响词汇表）
    print(f"词汇表大小: {len(word2idx)}")  # 打印词汇表总大小（应等于vocab_size=20000或略少）

    embedding_matrix = load_glove_embeddings(
        config['glove_path'], word2idx, config['embedding_dim']  # 加载GloVe词向量并与词汇表对齐，生成嵌入矩阵
    )

    # 分别创建三个数据集对象：传入各自的文本、标签、共享的词汇表和统一的序列长度
    train_dataset = SentimentDataset(train_texts, train_labels, word2idx, config['max_seq_len'])
    val_dataset = SentimentDataset(val_texts, val_labels, word2idx, config['max_seq_len'])
    test_dataset = SentimentDataset(test_texts, test_labels, word2idx, config['max_seq_len'])

    # 创建三个数据加载器（DataLoader负责将DataSet分批、打乱、多线程加载）
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
    # shuffle=True：每个epoch开始时随机打乱训练集顺序，增强泛化能力；collate_fn使用自定义的排序函数
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)
    # shuffle=False：验证/测试不需要打乱，保证每次评估结果一致且可复现
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader, test_loader, word2idx, idx2word, embedding_matrix  # 返回所有数据处理产物供后续模型训练使用


# ==============================================================================
# 第二部分：模型定义
# ==============================================================================


# ======================== 2.1 原始LSTM模型 ========================

class OriginalLSTM(nn.Module):
    """
    原始LSTM模型 —— 与项目原有代码结构完全一致

    网络结构: Embedding(随机初始化) → LSTM(1层, 单向) → Linear → 输出

    这是最简单的基线模型，仅作对比参照：
    - 无预训练词向量（随机初始化无法捕捉语义）
    - 单层单向LSTM（只能捕获前向依赖）
    - 无Dropout（容易过拟合）
    """

    def __init__(self, hidden_size, embedding_dim, vocab_size):
        """
        初始化原始LSTM模型

        Args:
            hidden_size: LSTM隐藏层维度（决定模型的记忆容量）
            embedding_dim: 词嵌入维度（此处为300但会随机初始化）
            vocab_size: 词汇表大小（决定Embedding层的参数规模）
        """
        super(OriginalLSTM, self).__init__()  # 调用父类nn.Module的构造函数，注册当前实例为PyTorch模块（必需步骤）
        self.embedding = nn.Embedding(vocab_size, embedding_dim)  # 词嵌入层：将整数索引映射为稠密向量（随机初始化，无语义先验）
        self.encoder = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size, num_layers=1)  # LSTM编码器：input_size接收嵌入维度，hidden_size设定隐状态维度，num_layers=1表示单层
        self.predictor = nn.Linear(hidden_size, 2)  # 全连接分类器：将LSTM最后时刻的隐藏状态投影到2维（对应正面/负面两类logits）

    def forward(self, seq):
        """
        前向传播：定义数据在网络中的流动路径

        数据流向: seq → Embedding → LSTM → 最后隐状态 → Linear → logits

        Args:
            seq: 输入序列索引张量，形状为(seq_len, batch_size)——注意这是LSTM要求的时间步优先格式

        Returns:
            preds: 分类预测logits，形状为(batch_size, 2)——每个样本对应[负面得分, 正面得分]
        """
        embedded = self.embedding(seq)  # 词嵌入查找：seq(seq_len, batch) → embedded(seq_len, batch, embedding_dim)
        output, (hidden, cell) = self.encoder(embedded)  # LSTM前向计算：output是每步输出(seq_len, batch, hidden)；hidden是最终隐状态(1, batch, hidden)；cell是最终细胞状态
        preds = self.predictor(hidden.squeeze(0))  # squeeze(0)去掉第0维(层数维)：hidden(1,batch,hidden) → (batch,hidden)；Linear映射到(batch,2)
        return preds  # 返回未经softmax的logits（CrossEntropyLoss内部会自动做SoftMax+Log）


# ======================== 2.2 改良LSTM模型 ========================

class ImprovedLSTM(nn.Module):
    """
    改良版LSTM模型（BiLSTM）

    网络结构: Embedding(GloVe) → Dropout → BiLSTM(2层) → MaxPool → Dropout → FC → 输出

    相比Original LSTM的关键改进点：
    - 使用GloVe预训练词向量（提供丰富语义先验知识）
    - 双向LSTM同时捕获前向和后文依赖（理解完整上下文）
    - 两层堆叠增加模型容量（学习更复杂的模式）
    - 多处Dropout防止过拟合（尤其在深度网络中很重要）
    - Max Pooling聚合全局信息（而非仅看最后一个时间步）
    """

    def __init__(self, hidden_size, embedding_dim, vocab_size,
                 num_layers=2, dropout=0.5, bidirectional=True,
                 embedding_matrix=None, freeze_embeddings=False):
        """
        初始化改良版BiLSTM模型

        Args:
            hidden_size: 每方向LSTM的隐藏层维度
            embedding_dim: GloVe词嵌入维度（300）
            vocab_size: 词汇表大小
            num_layers: LSTM堆叠层数（默认2层）
            dropout: Dropout概率（默认0.5，较高的dropout适合NLP任务）
            bidirectional: 是否双向（True=BiLSTM，捕获双向上下文）
            embedding_matrix: 预训练GloVe嵌入矩阵（None则随机初始化）
            freeze_embeddings: 是否冻结嵌入层（True时不更新词向量）
        """
        super(ImprovedLSTM, self).__init__()  # 调用父类构造函数完成模块注册
        self.hidden_size = hidden_size  # 存储隐藏层尺寸，供forward等方法引用
        self.bidirectional = bidirectional  # 记录是否为双向LSTM（影响后续池化层的输入维度计算）
        self.num_directions = 2 if bidirectional else 1  # 计算方向数：双向时LSTM输出维度翻倍（前向+后向拼接）

        self.embedding = nn.Embedding(vocab_size, embedding_dim)  # 创建词嵌入层：将词索引映射为稠密向量
        if embedding_matrix is not None:  # 如果提供了预训练嵌入矩阵（从GloVe加载的）
            self.embedding.weight = nn.Parameter(torch.FloatTensor(embedding_matrix))  # 将numpy矩阵转Parameter并赋值给嵌入层权重（覆盖随机初始化）
            if freeze_embeddings:  # 如果选择冻结词嵌入（fine-tuning场景可选）
                self.embedding.weight.requires_grad = False  # 设置requires_grad=False，训练过程中不会更新词向量（节省内存且保护预训练知识）

        self.embed_dropout = nn.Dropout(dropout)  # 嵌入层后的Dropout层：随机置零50%的嵌入向量元素，防止模型对特定词过度依赖
        self.encoder = nn.LSTM(
            input_size=embedding_dim,   # 输入维度等于嵌入维度（300）
            hidden_size=hidden_size,    # 每方向隐状态维度（如128）
            num_layers=num_layers,      # 堆叠层数（2层可学习更抽象的特征）
            dropout=dropout if num_layers > 1 else 0,  # 层间Dropout：仅在num_layers>1时生效（单层无需层间Dropout）
            bidirectional=bidirectional, # 启用双向模式（前向LSTM读左→右，反向LSTM读右→左）
            batch_first=False            # 输入格式：False=(seq_len, batch, feature)，与PyTorch RNN API默认一致
        )
        self.lstm_dropout = nn.Dropout(dropout)  # LSTM输出后的第二个Dropout层，进一步降低过拟合风险

        classifier_input_size = hidden_size * self.num_directions  # 分类器输入维度：单向=hidden_size，双向=2*hidden_size（前后向拼接）
        self.classifier = nn.Sequential(  # 定义分类器为一个有序容器（Sequential模块），依次执行以下层
            nn.Linear(classifier_input_size, hidden_size),  # 第一层全连接：将LSTM输出维度压缩到hidden_size（降维+非线性变换）
            nn.ReLU(),                                             # ReLU激活函数：引入非线性，f(x)=max(0,x)，计算简单且缓解梯度消失
            nn.Dropout(dropout),                                   # 第三处Dropout：在全连接层之间再次应用正则化
            nn.Linear(hidden_size, 2)                              # 输出层：将hidden_size映射到2维（对应正面/负面两类的logits）
        )

    def forward(self, seq):
        """
        前向传播：定义改良BiLSTM的数据流

        数据流向: seq → Embedding → Dropout → BiLSTM → MaxPool → Dropout → Classifier → logits

        Args:
            seq: 输入序列索引，形状为(seq_len, batch_size)

        Returns:
            logits: 分类预测值，形状为(batch_size, 2)
        """
        embedded = self.embed_dropout(self.embedding(seq))  # 先查嵌入表得向量，再经Dropout正则化：(seq, batch, embed_dim)
        output, (hidden, cell) = self.encoder(embedded)  # BiLSTM编码：output形状(seq_len, batch, hidden*directions)包含每个时间步的双向输出
        pooled = output.max(dim=0)[0]  # 全局最大池化：在第0维(时间步)上取最大值；(seq, batch, feat) → (batch, feat)，提取最显著特征
        pooled = self.lstm_dropout(pooled)  # 池化后再做一次Dropout正则化
        logits = self.classifier(pooled)  # 通过分类器得到最终输出：(batch, 2)的logits
        return logits  # 返回分类预测结果


# ======================== 2.3 Transformer模型 ========================

class PositionalEncoding(nn.Module):
    """
    正弦位置编码（Sinusoidal Positional Encoding）

    【为什么需要位置编码？】
    Transformer的自注意力机制本身是无序的——它会平等地关注序列中所有位置的词，
    无法像RNN那样自然地感知词的前后顺序。"我打你"和"你打我"词完全相同，
    但顺序不同含义完全相反。因此需要人为注入位置信息。

    【为什么用正弦余弦而非可学习的位置嵌入？】
    1. 固定公式生成的编码具有外推性：可以泛化到比训练时更长的序列
    2. 每个位置的编码唯一且确定，不依赖训练过程
    3. 不同维度使用不同频率的正弦波，形成类似二进制的位置表示

    公式:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
        其中pos是位置索引(0,1,2,...)，i是维度索引(0,1,...,d_model/2-1)
    """

    def __init__(self, d_model, max_len=512, dropout=0.1):
        """
        初始化位置编码模块

        Args:
            d_model: 模型维度（必须与Transformer内部的d_model一致，本例为256）
            max_len: 预计算的最大序列长度（超过此长度的位置将无法获取编码）
            dropout: 位置编码加入后的Dropout概率（对编码施加正则化，防止模型过度依赖绝对位置）
        """
        super(PositionalEncoding, self).__init__()  # 调用父类构造函数
        self.dropout = nn.Dropout(p=dropout)  # 创建Dropout层，将在forward中对位置编码后的结果应用随机置零

        # 预计算位置编码矩阵（一次性计算，forward时直接查表，无需重复计算）
        pe = torch.zeros(max_len, d_model)  # 创建全零矩阵：行数=max_len(最大位置数)，列数=d_model(模型维度)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # 生成位置向量[0,1,2,...,max_len-1]，unsqueeze(1)变为(max_len,1)的二维列向量

        # 计算分母项 div_term[i] = 10000^(2i/d_model)，使用指数和对数变换避免数值溢出
        # 原理：a^b = e^(b*ln(a))，这里a=10000, b=2i/d_model
        # 效果：低维(i小)变化慢（低频），高维(i大)变化快（高频），形成多尺度位置编码
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        # torch.arange(0, d_model, 2)：生成偶数维度索引[0,2,4,...,d_model-2]
        # -math.log(10000.0)/d_model：常数因子，控制频率衰减速率
        # 最终div_term的每个元素对应一个不同的波长，使得不同维度编码不同粒度的位置信息

        # 偶数维度(0,2,4,...)使用sin函数编码位置
        pe[:, 0::2] = torch.sin(position * div_term)
        # position * div_term：(max_len,1) * (d_model/2,) → 广播为(max_len, d_model/2)，每个位置×不同频率
        # sin()产生[-1,1]范围内的周期性值，偶数维度用正弦波

        # 奇数维度(1,3,5,...)使用cos函数编码位置（sin和cos相位差90°，共同构成完整位置表示）
        pe[:, 1::2] = torch.cos(position * div_term)  # 与偶数维度使用相同的频率参数div_term，但用余弦函数

        # 添加batch维度: (1, max_len, d_model)
        pe = pe.unsqueeze(0)  # 在第0维插入新维度，变为(1, max_len, d_model)，便于后续与batch数据广播相加
        # register_buffer的作用：将pe注册为模型的状态缓冲区（buffer）
        # buffer的特点：①随模型一起保存/加载（state_dict中包含）；②不参与梯度计算（不是Parameter）；③可在不同设备间移动
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        前向传播：将位置编码加到输入嵌入上

        技术原理：
        - 位置编码采用加法而非拼接，保持维度不变
        - 只取x的实际序列长度对应的位置编码（而非整个max_len），适应变长输入
        - 加法操作让模型可以同时学习相对位置关系（因为PE(pos+k)-PE(pos)可由注意力层学到）

        Args:
            x: 输入张量，形状为(batch_size, seq_len, d_model)——来自词嵌入层或投影层的输出

        Returns:
            加入位置编码并通过Dropout后的张量，形状仍为(batch_size, seq_len, d_model)
        """
        # x.size(1)获取实际序列长度（可能小于max_len，因为短句已被padding到max_seq_len=50）
        # self.pe[:, :x.size(1), :]：取位置编码矩阵的前seq_len行，丢弃多余位置
        # 广播相加：(batch, seq_len, d_model) + (1, seq_len, d_model) → (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)  # 对位置编码后的结果应用Dropout正则化，然后返回


class TransformerSentiment(nn.Module):
    """
    基于Transformer Encoder的情感分析模型

    网络结构:
        Embedding(GloVe, 300d) → 线性投影(300→d_model) → 位置编码
        → N × TransformerEncoderLayer → CLS池化/平均池化 → 分类头 → 输出

    【与LSTM的核心区别】
    1. 自注意力机制替代RNN序列建模：
       - 可并行计算所有位置（O(1) vs O(n)串行依赖），训练速度快
       - 任意两个位置间的距离都是一步直达（解决长期依赖问题）
       - 通过多头机制从不同表示子空间学习多种关系

    2. 位置编码替代RNN的隐式位置感知：
       - RNN按顺序处理天然知道位置信息
       - Transformer需要显式注入正弦位置编码

    3. 编码器堆叠实现深层特征提取：
       - 每层Encoder Layer包含：自注意力 → 残差连接+LayerNorm → FFN → 残差连接+LayerNorm
       - 多层堆叠逐步提炼更高层次的语义抽象
    """

    def __init__(self, vocab_size, embedding_dim=300, d_model=256,
                 nhead=8, num_layers=4, dim_feedforward=512,
                 dropout=0.1, max_seq_len=50,
                 embedding_matrix=None, freeze_embeddings=False,
                 pooling='mean'):
        """
        初始化Transformer情感分析模型

        Args:
            vocab_size: 词汇表总大小（决定Embedding层的参数量）
            embedding_dim: GloVe词嵌入维度（固定为300，与GloVe.6B.300d一致）
            d_model: Transformer模型内部维度（所有子层的输入输出维度，需能被nhead整除）
            nhead: 多头注意力的头数（将d_model拆分为nhead个子空间并行计算）
            num_layers: TransformerEncoderLayer的堆叠层数（越深表达能力越强但也更容易过拟合）
            dim_feedforward: 前馈神经网络(FFN)的中间层维度（通常是d_model的2~4倍，提供足够的非线性变换能力）
            dropout: 各层通用的Dropout概率（Transformer通常用0.1~0.3，本例因数据量较大用0.3防过拟合）
            max_seq_len: 最大序列长度（决定位置编码的最大支持长度）
            embedding_matrix: GloVe预训练嵌入矩阵（None则随机初始化）
            freeze_embeddings: 是否冻结嵌入层参数（True时词向量不参与训练）
            pooling: 序列聚合方式——'mean'为平均池化（忽略padding位置），'cls'为首token池化（类似BERT）
        """
        super(TransformerSentiment, self).__init__()  # 调用父类nn.Module的__init__完成模块注册

        self.d_model = d_model  # 保存模型维度供其他方法引用
        self.pooling = pooling  # 保存池化策略选择

        # 【第1层：词嵌入层】使用GloVe预训练词向量作为初始语义表示
        # padding_idx=0：告诉PyTorch索引0是特殊填充位，其梯度始终为零（即使其他位置更新）
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embedding_matrix is not None:  # 如果提供了GloVe预训练矩阵
            self.embedding.weight = nn.Parameter(torch.FloatTensor(embedding_matrix))  # 将numpy矩阵转为可训练Parameter并赋给嵌入层权重
            # 保留<pad>位置(index=0)为全零向量：确保padding token在任何时候都不携带语义信息
            self.embedding.weight.data[0] = torch.zeros(embedding_dim)  # 显式将第0行（<pad>的嵌入向量）重置为全零
            if freeze_embeddings:  # 如果启用冻结模式（适用于小数据集场景，防止破坏预训练知识）
                self.embedding.weight.requires_grad = False  # 设置梯度追踪关闭，训练循环中将跳过此参数的更新

        # 【第2层：线性投影层】将300维GloVe向量投影到d_model维（本例为256维）
        # 为什么需要这一层？
        # - GloVe预训练向量是固定的300维，而Transformer内部统一使用d_model维度
        # - 通过线性变换可以将外部知识适配到模型的内部表示空间
        # - 投影层也是可学习的，允许模型调整预训练向量以更好地适应下游任务
        self.input_projection = nn.Linear(embedding_dim, d_model)  # 全连接层：(300,) → (d_model,)，权重矩阵shape=(d_model, 300)

        # 【第3层：位置编码】注入序列位置信息（详见PositionalEncoding类的注释）
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_seq_len + 1, dropout=dropout)
        # max_len设为max_seq_len+1：预留1个位置的余量（虽然本例固定padding到50，但+1更安全）

        # 【第4层：Transformer编码器】——模型的核心组件
        # 首先定义单层编码器的配置规格（Encoder Layer是重复堆叠的基本单元）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,             # 模型维度（256）：自注意力和FFN的输入输出都为此维度
            nhead=nhead,                 # 注意力头数（8）：每个头的key/query/value维度为d_model/nhead=32
            dim_feedforward=dim_feedforward, # FFN中间层维度（512）：先升维到512再降回256，提供非线性变换能力
            dropout=dropout,             # 各子层内部的Dropout率（0.3）：应用于注意力权重和FFN输出
            batch_first=True,            # 输入格式为(batch, seq_len, feature)——更直观，符合现代习惯
            activation='gelu'            # 使用GELU激活函数（Gaussian Error Linear Unit）：比ReLU更平滑，在BERT等大规模预训练模型中表现更好
        )
        # 堆叠num_layers层编码器：将上面定义的单层配置复制num_layers份并串联起来
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,  # 传入单层配置作为模板
            num_layers=num_layers         # 复制4层，形成深层的特征提取管道
        )
        # 4层编码器的数据流：输入 → EncLayer1 → EncLayer2 → EncLayer3 → EncLayer4 → 输出
        # 每层内部流程：MultiHeadAttention → Add&LayerNorm → FeedForward → Add&LayerNorm

        # 【第5层：Layer Norm】编码器输出后的额外归一化层
        # 虽然每个EncoderLayer内部已有LayerNorm，但在输出端再加一层可以：
        # - 进一步稳定后续分类器的输入分布
        # - 缓解深层网络中数值范围膨胀的问题
        self.layer_norm = nn.LayerNorm(d_model)  # 对最后一维(d_model)做归一化：标准化每个特征的均值和方差

        # 【第6层：分类头】将序列表示映射到类别空间
        self.classifier = nn.Sequential(  # 用Sequential封装多层分类器，简化前向传播代码
            nn.Linear(d_model, d_model // 2),  # 第一层：d_model(256) → d_model/2(128)，降维并提取判别特征
            nn.GELU(),                          # GELU激活：平滑的非线性变换，相比ReLU在负区间有非零梯度
            nn.Dropout(dropout),                # Dropout正则化：随机置零30%神经元，提高泛化能力
            nn.Linear(d_model // 2, 2)          # 输出层：128 → 2，得到两类(正面/负面)的logits
        )

        # 【Padding Mask】存储padding token的索引值，用于在注意力计算时屏蔽无效位置
        self._pad_idx = 0  # <pad> token的索引值为0（在build_vocab时定义的约定）

        # 参数初始化：使用Xavier均匀初始化（Glorot初始化）
        # Xavier初始化原理：使每层输出的方差等于输入的方差，避免信号在前向传播中逐渐消失或爆炸
        # 对于Transformer这种深度网络尤其重要，有助于稳定训练初期的梯度流动
        self._init_weights()

    def _init_weights(self):
        """
        Xavier均匀初始化线性层和嵌入投影层的权重

        初始化策略详解：
        - nn.Linear权重：Xavier Uniform（从均匀分布U(-sqrt(6/(fan_in+fan_out)), sqrt(6/(fan_in+fan_out)))采样）
          fan_in是输入维度，fan_out是输出维度
        - nn.Linear偏置：初始化为全零（常见做法，对称破缺由权重打破即可）
        - nn.LayerNorm权重：初始化为全1（初始时归一化层相当于恒等映射，不改变信号）
        - nn.LayerNorm偏置：初始化为全零（同上理由）
        """
        for module in self.modules():  # 遍历模型的所有子模块（包括嵌套的子模块）
            if isinstance(module, nn.Linear):  # 如果当前模块是全连接层（包括input_projection和classifier内的层）
                nn.init.xavier_uniform_(module.weight)  # Xavier均匀初始化权重矩阵
                if module.bias is not None:  # 如果该层有偏置项（有些Linear可能没有bias）
                    nn.init.zeros_(module.bias)  # 将偏置初始化为零向量
            elif isinstance(module, nn.LayerNorm):  # 如果当前模块是层归一化层
                nn.init.ones_(module.weight)  # 缩放参数γ初始化为1（归一化后乘以1不改变值）
                nn.init.zeros_(module.bias)  # 平移参数β初始化为0（归一化后加0不改变值）

    def _create_padding_mask(self, src):
        """
        创建padding掩码（Padding Mask），用于指示哪些位置是填充的无效token

        【为什么需要Padding Mask？】
        句子长度不一但需要组成batch统一处理，短句用<pad>填充到相同长度。
        但这些padding位置没有实际语义含义，如果不屏蔽：
        - 注意力机制会"关注"无意义的padding位置，分散对真实内容的注意力
        - padding位置的噪声会影响Query-Key点积的结果，污染Attention输出
        - 可能导致模型学会利用padding的规律来作弊（比如根据句子长度判断情感）

        【技术原理】
        PyTorch的TransformerEncoder接受src_key_padding_mask参数：
        - 形状为(batch_size, seq_len)的布尔张量
        - True位置表示该位置是padding，应被忽略（注意力分数设为-inf，softmax后趋近于0）
        - False位置表示真实token，正常参与注意力计算

        Args:
            src: 输入序列索引张量，形状为(batch_size, seq_len)，每个元素是词在词汇表中的索引

        Returns:
            mask: 布尔掩码张量，形状为(batch_size, seq_len)，True表示padding位置，False表示有效token
        """
        # src == self._pad_idx：逐元素比较，判断每个位置是否等于0（<pad>的索引）
        # 结果为布尔张量，True表示该位置是padding，需要在注意力计算时被忽略
        return (src == self._pad_idx)

    def forward(self, src):
        """
        前向传播：完整定义数据在Transformer模型中的流动路径

        详细数据流：
            src(batch, seq_len)
              ↓ Embedding
            embedded(batch, seq_len, 300)     ← GloVe词向量查询
              ↓ Linear Projection
            projected(batch, seq_len, 256)    ← 维度对齐到d_model
              ↓ Positional Encoding
            encoded(batch, seq_len, 256)      ← 注入位置信息
              ↓ Transformer Encoder ×4层
            transformer_out(batch, seq_len, 256) ← 深层上下文化表示
              ↓ Layer Norm
            normalized(batch, seq_len, 256)    ← 稳定数值范围
              ↓ Pooling（mean或cls）
            pooled(batch, 256)                 ← 序列→固定长度向量
              ↓ Classifier
            logits(batch, 2)                   ← 最终分类预测

        Args:
            src: 输入序列索引张量，形状为(batch_size, seq_len)
                 注：Transformer模型使用batch_first格式，不需要像LSTM那样转置

        Returns:
            logits: 分类预测logits张量，形状为(batch_size, 2)
                    每行对应一个样本，两列分别是负面类和正面类的原始分数（未经softmax）
        """
        # 【前置步骤】在embedding之前基于原始输入src创建padding掩码
        # 此时src还是整数索引，最容易识别哪些位置是padding（==0）
        padding_mask = self._create_padding_mask(src)

        # 【第1步：词嵌入 + 线性投影到d_model维】
        # src: (batch, seq_len) → embedded: (batch, seq_len, 300)
        embedded = self.embedding(src)  # Embedding层查找表：每个整数索引映射为一行300维GloVe向量
        # projected: (batch, seq_len, d_model=256)
        projected = self.input_projection(embedded)  # 线性投影：将300维GloVe向量变换到Transformer的256维内部空间

        # 【第2步：加入位置编码】
        # 位置编码使模型能够区分"我爱你"和"你爱我"这样词相同但顺序不同的句子
        encoded = self.positional_encoding(projected)  # 加上正弦位置编码并施加Dropout

        # 【第3步：通过Transformer编码器（核心！）】
        # src_key_padding_mask参数：将padding mask传给编码器，使其在计算自注意力时忽略padding位置
        # 内部机制：mask=True的位置，注意力分数会被设置为负无穷(-inf)，经softmax后趋近于0
        # encoded: (batch, seq_len, d_model) → transformer_out: (batch, seq_len, d_model)
        transformer_out = self.encoder(encoded, src_key_padding_mask=padding_mask)
        # 经过4层Encoder Layer后，每个位置的表达式已经融合了全局上下文信息（自注意力的本质）

        # 【第4步：Layer Norm归一化】
        transformer_out = self.layer_norm(transformer_out)  # 对最后一维做层归一化，稳定数值分布，利于后续分类器收敛

        # 【第5步：序列聚合 —— 将变长序列的表示压缩为固定长度向量】
        if self.pooling == 'cls':
            # CLS池化方式：取第一个位置的输出（类似BERT的做法，假设第一个token聚合了全局信息）
            # 本例中没有特殊的[CLS] token，所以这种方式可能不如mean pooling鲁棒
            pooled = transformer_out[:, 0, :]  # 切片：取所有batch的第0个位置，形状(batch, d_model)
        else:
            # 平均池化方式（推荐）：对所有非padding位置的特征向量取平均值
            # 这种方式的优点：充分利用了所有位置的信息，且自动排除padding的影响
            mask_expanded = (~padding_mask).unsqueeze(-1).float()
            # ~padding_mask：布尔取反（True→False, False→True），现在True表示有效位置
            # unsqueeze(-1)：在最后一维插入新维度，(batch, seq_len) → (batch, seq_len, 1)
            # .float()：转为浮点型(0.0/1.0)，用于后续的乘法运算（布尔不能直接参与浮点乘法）
            # 结果mask_expanded是一个"有效性掩码"：有效位置为1.0，padding位置为0.0

            sum_out = (transformer_out * mask_expanded).sum(dim=1)
            # transformer_out * mask_expanded：逐元素相乘，将padding位置的特征置零（乘以0）
            # .sum(dim=1)：在第1维(seq_len)上求和，得到(batch, d_model)——所有有效位置特征之和

            count = mask_expanded.sum(dim=1).clamp(min=1)
            # .sum(dim=1)：计算每个样本的有效token数量（即非padding的真实词数）
            # .clamp(min=1)：将最小值钳制为1，防止除以0（理论上不可能全padding，但防御性编程）
            # 结果count形状为(batch, 1)，每行是该样本的有效长度

            pooled = sum_out / count  # 有效位置特征之和 ÷ 有效位置数 = 平均特征向量，形状(batch, d_model)

        # 【第6步：分类】
        logits = self.classifier(pooled)  # 通过两层全连接分类器：(batch, d_model) → (batch, 2)

        return logits  # 返回logits，损失函数CrossEntropyLoss会在内部做softmax+负对数似然


# ==============================================================================
# 第三部分：训练与评估
# ==============================================================================


def count_parameters(model):
    """
    统计模型的可训练参数总量（单位：个）

    用于评估模型复杂度和资源需求，也用于三模型对比时的效率分析。

    Args:
        model: PyTorch神经网络模型（nn.Module的实例）

    Returns:
        total: 所有requires_grad=True的参数的总元素个数（整数）
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
    # model.parameters()：迭代模型所有参数（包括weight和bias）
    # if p.requires_grad：筛选出参与梯度更新的参数（排除冻结的embedding等）
    # p.numel()：返回该参数张量的元素总数（如一个(256, 128)的权重矩阵有32768个参数）
    # sum(...)：累加所有可训练参数的数量


class WarmupCosineScheduler:
    """
    Warmup + 余弦退火学习率调度器

    【为什么要用这个调度器？——针对Transformer训练的专门优化】

    传统学习率策略（如ReduceLROnPlateau）对Transformer效果不佳的原因：
    1. Transformer使用Adam优化器+Layer Norm，初期梯度可能不稳定
    2. 大学习率起步可能导致训练初期loss震荡甚至发散
    3. 后期需要细腻的学习率衰减来精细调优

    WarmupCosineScheduler的两阶段设计：

    【阶段1：Warmup预热期】（前warmup_steps步）
    - 学习率从0线性增长到峰值lr_peak
    - 目的：训练初期模型参数接近随机初始化，梯度估计不准确；
      小学习率可以让模型先"观察"数据的整体趋势，建立稳定的梯度方向
    - 类比：就像开车起步要先慢慢踩油门，不能一脚到底

    【阶段2：余弦退火期】（warmup_steps之后到total_steps）
    - 学习率按余弦曲线从峰值缓慢下降到最小值
    - 余弦曲线特点：前期下降慢（继续充分探索），后期下降快（精细微调）
    - 相比阶梯式下降(step decay)更加平滑，避免学习率突变导致的训练不稳定
    - 公式：lr = lr_min + 0.5*(lr_peak-lr_min)*(1 + cos(π*progress))
    """

    def __init__(self, optimizer, warmup_steps, total_steps, peak_lr=1e-3, min_lr=1e-6):
        """
        初始化Warmup余弦调度器

        Args:
            optimizer: PyTorch优化器对象（如Adam/AdamW），调度器将直接修改其param_groups中的'lr'
            warmup_steps: 预热步数（建议设为总步数的5%~10%，本例750步≈3个epoch）
            total_steps: 总训练步数 = epochs × steps_per_epoch（用于计算余弦退火的进度百分比）
            peak_lr: 峰值学习率（预热结束时达到的最大值，通常就是optimizer的初始lr）
            min_lr: 最小学习率（训练结束时的最低学习率，设置很小的值如1e-6防止完全停止学习）
        """
        self.optimizer = optimizer  # 保存优化器引用，后续step()方法将通过它修改学习率
        self.warmup_steps = warmup_steps  # 保存预热步数阈值
        self.total_steps = total_steps  # 保存总步数上限
        self.peak_lr = peak_lr  # 保存峰值学习率
        self.min_lr = min_lr  # 保存最小学习率（学习率下界）
        self.current_step = 0  # 当前已执行的训练步数计数器（从0开始，每次step()+1）

    def step(self):
        """
        更新学习率（在每个训练batch/步之后调用一次）

        根据当前步数处于哪个阶段，计算并设置新的学习率：
        - 步数 ≤ warmup_steps：线性增长阶段
        - 步数 > warmup_steps：余弦退火阶段
        """
        self.current_step += 1  # 步数计数器递增（先+1再计算，因为第1步应该已经有非零学习率）

        if self.current_step <= self.warmup_steps:
            # ===== Warmup阶段：线性增长 =====
            # 线性插值公式：lr = peak_lr × (current_step / warmup_steps)
            # 当current_step=0时lr=0；当current_step=warmup_steps时lr=peak_lr
            # 线性增长的好处：平稳过渡，不会突然跳变大学习率
            lr = self.peak_lr * self.current_step / self.warmup_steps
        else:
            # ===== 余弦退火阶段 =====
            progress = (self.current_step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            # progress：退火阶段的进度百分比（0.0=刚结束warmup，1.0=训练结束）
            # 分子：当前步数减去warmup步数 = 已进入退火阶段的步数
            # 分母：总步数减去warmup步数 = 退火阶段的总步数
            progress = min(progress, 1.0)  # 钳制progress不超过1.0（防止因epoch数不是整数导致超出范围）
            # 余弦退火公式：lr = lr_min + 0.5*(lr_peak - lr_min)*(1 + cos(π*progress))
            # 当progress=0时，cos(0)=1，lr = lr_min + 0.5*(lr_peak-lr_min)*2 = lr_peak ✓
            # 当progress=1时，cos(π)=-1，lr = lr_min + 0.5*(lr_peak-lr_min)*0 = lr_min ✓
            # 中间按余弦曲线平滑过渡
            lr = self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            # 遍历优化器的所有参数组（通常只有一个组，但如果对不同层设不同lr则有多个）
            param_group['lr'] = lr  # 统一将学习率更新为刚计算出的新值

    def get_lr(self):
        """
        获取当前的学习率数值（用于日志记录和监控）

        Returns:
            current_lr: 当前生效的学习率（float类型）
        """
        return self.optimizer.param_groups[0]['lr']
        # param_groups[0]取第一个参数组（通常只有这一个），访问其'lr'字段获取当前学习率


def train_one_epoch(model, train_loader, optimizer, criterion, device,
                    clip_grad=1.0, is_transformer=False, scaler=None,
                    step_scheduler=None):
    """
    训练单个epoch（遍历训练集一次）

    【训练流程详解】
    1. 设置model.train()模式（启用Dropout/BatchNorm的训练行为）
    2. 遍历train_loader的每个batch：
       a. 将数据移至指定设备(GPU/CPU)
       b. 如是LSTM则转置以满足(seq_len, batch)格式要求
       c. 清零梯度（防止梯度累积）
       d. 前向传播计算输出和损失
       e. 反向传播计算梯度
       f. 梯度裁剪（防止梯度爆炸）
       g. 更新参数
       h. 更新学习率（如果是步级调度器）
       i. 累计损失用于计算epoch平均损失
    3. 返回平均损失

    Args:
        model: 要训练的神经网络模型（nn.Module实例）
        train_loader: 训练集的DataLoader（每次迭代返回一个batch的数据）
        optimizer: 参数优化器（如torch.optim.Adam）
        criterion: 损失函数（如CrossEntropyLoss，衡量预测与真实标签的差异程度）
        device: 计算设备（'cuda'或'cpu'，决定张量存放位置）
        clip_grad: 梯度裁剪阈值（默认1.0，梯度范数超过此值将被缩放，防止梯度爆炸导致NaN）
        is_transformer: 是否为Transformer模型（决定输入是否需要转置：LSTM要，Transformer不要）
        scaler: 混合精度训练的GradScaler对象（None表示不用混合精度；非None则在GPU上使用FP16加速）
        step_scheduler: 步级学习率调度器（如WarmupCosineScheduler的实例，每个batch后调用step()更新lr）

    Returns:
        avg_loss: 该epoch内所有样本的平均损失（加权平均，按样本数加权）
    """
    model.train()  # 将模型设置为训练模式：启用Dropout的随机置零、BatchNorm使用当前batch统计量
    total_loss = 0.0  # 累计损失总和（用于最终计算平均）
    total_samples = 0  # 累计样本数（用于计算加权平均，因为最后一个batch可能不满）

    for batch_text, batch_label in train_loader:  # 遍历训练数据加载器的每一个batch
        batch_text = batch_text.to(device)  # 将文本张量从CPU转移到指定设备(GPU)，加速矩阵运算
        batch_label = batch_label.to(device)  # 将标签张量同样转移到指定设备

        # 格式适配：LSTM和Transformer对输入张量的维度顺序要求不同
        # Transformer使用batch_first=True，输入应为(batch, seq_len)——DataLoader默认输出的格式
        # LSTM使用batch_first=False，输入应为(seq_len, batch)——需要转置
        if not is_transformer:
            batch_text = batch_text.t()  # 转置张量：(batch, seq_len) → (seq_len, batch)，满足LSTM的输入规范

        optimizer.zero_grad()  # 清零模型所有参数的梯度（PyTorch默认梯度是累积的，不清零会导致新旧梯度叠加）

        # 分支A：混合精度训练路径（仅GPU可用且有scaler时走此分支）
        if scaler is not None and device.type == 'cuda':
            # 【混合精度训练技术详解】
            # 传统训练全程使用FP32（32位浮点），计算精确但显存占用大、速度较慢
            # 混合精度的核心思想：
            #   - 前向传播：大部分计算用FP16（半精度），节省显存并利用Tensor Core硬件加速
            #   - 反向传播：梯度也在FP16下计算，但可能发生下溢（太小变成0）
            #   - GradScaler作用：动态调整loss的缩放因子，防止FP16梯度下溢的同时保持FP32精度的参数更新
            #   - 参数更新：始终在FP32下进行（master weights），确保精度
            with autocast():  # 进入自动混合精度上下文管理器：在此作用域内，PyTorch自动将合适操作转为FP16
                outputs = model(batch_text)  # FP16前向传播：计算速度提升约2倍，显存占用减少约50%
                loss = criterion(outputs, batch_label)  # FP16计算损失值（可能精度略低但足够用于梯度方向）
            scaler.scale(loss).backward()  # 用scaler缩放后的损失做反向传播：scale(loss)放大梯度防止FP16下溢
            scaler.unscale_(optimizer)  # 在裁剪前先取消缩放：将梯度恢复到原始尺度（否则裁剪阈值需要相应调整）
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)  # 梯度范数裁剪：如果梯度L2范数>clip_grad，则等比例缩小所有梯度
            scaler.step(optimizer)  # 检查梯度是否有inf/nan：若无异常则用FP32的master weights更新参数；若有则跳过本次更新
            scaler.update()  # 更新scaler的缩放因子：如果上次跳过了更新则增大scale，反之适当减小
        else:
            # 分支B：标准FP32训练路径（CPU或未启用混合精度时使用）
            outputs = model(batch_text)  # 标准FP32前向传播：精度最高但速度和显存效率不如FP16
            loss = criterion(outputs, batch_label)  # 计算损失：CrossEntropyLoss = -log(softmax(output)[true_class])
            loss.backward()  # 反向传播：从损失出发，用链式法则逐层计算每个参数的梯度（存储在.grad属性中）
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)  # 梯度裁剪：防止梯度爆炸（RNN/Transformer容易出现）
            optimizer.step()  # 执行参数更新：θ = θ - lr × gradient（SGD/Adam的具体更新公式由优化器类型决定）

        # 【步级学习率更新】（区别于传统的per-epoch更新）
        # Warmup调度器需要在每个训练步(batch)之后立即更新学习率
        # 因为warmup阶段学习率变化很快，per-epoch更新太粗糙了
        if step_scheduler is not None:  # 如果提供了步级调度器（即use_warmup=True时传入的WarmupCosineScheduler实例）
            step_scheduler.step()  # 调用调度器的step()方法，根据当前步数重新计算并设置新的学习率

        # 累计本轮batch的损失和样本数（用于计算整个epoch的加权平均损失）
        total_loss += loss.item() * batch_label.size(0)  # loss.item()取出Python标量；×batch_size得到该batch的总损失
        total_samples += batch_label.size(0)  # 累计已处理的样本总数（含最后一个可能不满的batch）

    return total_loss / total_samples  # 返回该epoch的平均损失（加权平均：总损失÷总样本数）


def evaluate(model, data_loader, criterion, device, is_transformer=False):
    """
    在给定数据集（验证集或测试集）上评估模型性能

    【评估模式 vs 训练模式的区别】
    - model.eval()关闭Dropout（不再随机置零）和BatchNorm（使用全局统计量而非当前batch的）
    - torch.no_grad()禁用梯度计算（大幅减少内存占用和计算开销，因为推理时不需要反向传播）
    - 不做任何参数更新，纯粹做前向传播收集预测结果

    Args:
        model: 要评估的已训练模型
        data_loader: 数据加载器（验证集或测试集的DataLoader，通常shuffle=False）
        criterion: 损失函数（与训练时使用的一致，用于计算评估损失）
        device: 计算设备
        is_transformer: 是否为Transformer模型（决定输入是否需要转置）

    Returns:
        avg_loss: 平均损失值（所有样本损失的均值）
        accuracy: 准确率（0.0到1.0之间的浮点数，1.0表示100%正确）
    """
    model.eval()  # 将模型设置为评估模式：禁用Dropout和BatchNorm的训练行为
    total_loss = 0.0  # 累计损失总和
    total_correct = 0  # 累计预测正确的样本数
    total_samples = 0  # 累计样本总数

    with torch.no_grad():  # 禁用梯度计算的上下文管理器：在此块内的所有操作不构建计算图，节省大量显存和计算时间
        for batch_text, batch_label in data_loader:  # 遍历数据加载器的每个batch
            batch_text = batch_text.to(device)  # 将数据移至指定设备
            batch_label = batch_label.to(device)  # 同上

            if not is_transformer:  # LSTM需要转置输入格式
                batch_text = batch_text.t()  # (batch, seq_len) → (seq_len, batch)

            outputs = model(batch_text)  # 前向传播：得到(batch, 2)的logits
            loss = criterion(outputs, batch_label)  # 计算该batch的平均损失

            # 累计损失
            total_loss += loss.item() * batch_label.size(0)  # 加权累计：单样本损失 × 该batch的样本数

            # 计算预测准确率
            preds = outputs.argmax(dim=1)  # argmax取logits最大值的索引：0=预测负面，1=预测正面
            total_correct += (preds == batch_label).sum().item()  # 比较预测和真实标签，统计正确数量；.item()转为Python int
            total_samples += batch_label.size(0)  # 累计样本总数

    avg_loss = total_loss / total_samples  # 计算平均损失
    accuracy = total_correct / total_samples  # 计算总体准确率（正确数/总数）
    return avg_loss, accuracy  # 返回评估指标元组


def train_model(model, train_loader, val_loader, test_loader, config,
                model_name="model", is_transformer=False,
                use_warmup=False, use_label_smoothing=False, use_amp=False):
    """
    完整的训练流程（含学习率调度、早停、混合精度等优化策略）

    这是整个项目的核心训练函数，整合了：
    - 模型初始化与设备转移
    - 优化器和损失函数的选择与配置
    - 学习率调度策略的选择（Transformer用Warmup+Cosine，LSTM用ReduceLROnPlateau）
    - 混合精度训练的初始化（GradScaler）
    - 早停机制（Early Stopping）：验证损失连续N个epoch不下降则停止训练
    - 训练历史记录（每个epoch的loss/accuracy/lr/time等指标）
    - 最佳模型保存与恢复

    Args:
        model: 待训练的模型实例
        train_loader: 训练集DataLoader
        val_loader: 验证集DataLoader（用于超参选择和早停判断）
        test_loader: 测试集DataLoader（用于最终性能评估）
        config: 超参数配置字典
        model_name: 模型名称字符串（用于保存文件的命名和日志打印）
        is_transformer: 是否为Transformer模型（影响输入格式和学习率策略）
        use_warmup: 是否使用Warmup+余弦退火学习率调度
        use_label_smoothing: 是否使用标签平滑正则化
        use_amp: 是否使用自动混合精度训练(AMP)

    Returns:
        history: 字典，包含完整的训练历史记录（各epoch的loss/acc/time/lr等）和最终测试结果
    """
    model = model.to(DEVICE)  # 将模型的所有参数和缓冲区移动到指定设备（GPU/CPU），确保数据和模型在同一设备上

    param_count = count_parameters(model)  # 统计模型的可训练参数总量（用于日志输出和后续效率对比）
    print(f"\n{'='*60}")
    print(f"模型: {model_name}")  # 打印模型名称标识
    print(f"可训练参数量: {param_count:,}")  # 打印参数量（千分位格式化，如"12,345,678"）
    print(f"优化策略: Warmup={'是' if use_warmup else '否'}, "
          f"标签平滑={'是' if use_label_smoothing else '否'}, "
          f"混合精度={'是' if use_amp else '否'}")  # 打印当前启用的优化策略组合
    print(f"{'='*60}")

    # 【优化器选择】
    # Transformer和LSTM使用不同的学习率：
    # - Transformer：使用专用较低的learning_rate（3e-4），配合AdamW更适合Transformer的动力学特性
    # - LSTM：使用通用学习率（0.001），配合普通Adam效果良好
    actual_lr = config.get('transformer_lr', config['learning_rate']) if is_transformer else config['learning_rate']
    # dict.get(key, default)：尝试获取transformer_lr键，不存在则fallback到learning_rate
    optimizer = optim.Adam(model.parameters(), lr=actual_lr, weight_decay=1e-5)
    # Adam优化器：自适应学习率算法（结合动量和RMSprop优点）
    # weight_decay=1e-5：L2正则化系数（权重衰减），对大权重施加微小惩罚，防止过拟合

    # 【损失函数选择】
    if use_label_smoothing:
        # 标签平滑（Label Smoothing）正则化技术：
        # 传统做法使用"硬标签"（one-hot：[1,0]或[0,1]），模型容易过度自信
        # 标签平滑将其"软化"为：正面=[0.05, 0.95]，负面=[0.95, 0.05]
        # 效果：
        #   1. 防止模型对训练集过拟合（不追求100%置信度）
        #   2. 提高模型的校准能力（预测概率更能反映真实的正确概率）
        #   3. 增强泛化性能，尤其在标签有噪声的情况下
        # label_smoothing=0.05：将5%的概率质量从正确类别分配给错误类别
        criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.1))
    else:
        # 标准交叉熵损失：直接使用硬标签(one-hot)进行监督学习
        criterion = nn.CrossEntropyLoss()

    # 【学习率调度器选择】
    if use_warmup:
        # Transformer使用自定义的Warmup + 余弦退火调度器
        total_steps = len(train_loader) * config['epochs']
        # 总训练步数 = 每epoch的batch数 × epoch数（调度器需要知道总共要走多少步才能规划余弦曲线）
        scheduler = WarmupCosineScheduler(
            optimizer,                              # 关联的优化器
            warmup_steps=config.get('warmup_steps', 500),  # 预热步数（从config读取，默认500）
            total_steps=total_steps,                # 总步数上限
            peak_lr=actual_lr                       # 峰值学习率 = 优化器的初始学习率
        )
    else:
        # LSTM使用PyTorch内置的 ReduceLROnPlateau 调度器
        # 工作原理：监控某个指标（如验证损失），如果连续patience个epoch没有改善，就将学习率乘以factor
        # mode='min'：希望监控指标（val_loss）越小越好；factor=0.5：每次衰减为原来的一半；patience=2：容忍2个epoch不改善
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2
        )

    # 【混合精度训练初始化】
    # GradScaler是混合精度训练的核心组件，负责动态管理loss的缩放因子
    # 仅在GPU设备上启用AMP（CPU不支持Tensor Core，使用FP16反而可能更慢）
    scaler = GradScaler() if (use_amp and DEVICE.type == 'cuda') else None

    # 【早停机制初始化】
    best_val_loss = float('inf')  # 记录目前最优的验证损失（初始设为无穷大，任何实际损失都会更优）
    patience_counter = 0  # 耐心计数器：记录连续多少个epoch验证损失没有改善
    # Transformer需要更大的耐心值（7 vs 5），原因：
    # - Warmup阶段前期学习率很低，模型几乎没在学习，val loss自然不会下降
    # - 过早停止可能错过warmup结束后的快速收敛期
    early_stop_patience = 7 if is_transformer else 5

    # 【训练历史记录字典】
    # 用于存储每个epoch的关键指标，后续用于可视化和对比分析
    history = {
        'train_loss': [],      # 每个epoch的训练损失列表
        'val_loss': [],        # 每个epoch的验证损失列表
        'val_accuracy': [],    # 每个epoch的验证准确率列表
        'test_loss': [],       # 每个epoch的测试损失列表（每个epoch结束后都测一次，用于观察泛化情况）
        'test_accuracy': [],   # 每个epoch的测试准确率列表
        'epoch_time': [],      # 每个epoch耗时（秒）列表
        'learning_rates': [],  # 每个epoch结束时的学习率列表
    }

    best_model_state = None  # 保存最佳验证损失对应的模型状态字典（用于早停后恢复最佳模型）

    # ==================== 主训练循环 ====================
    # 步级调度器引用：Warmup调度器需要传入train_one_epoch在每步更新lr
    # ReduceLROnPlateau是epoch级的，在循环末尾单独调用scheduler.step()
    step_scheduler = None  # 默认为空（LSTM不使用步级调度）
    if use_warmup:  # 如果启用了Warmup策略
        step_scheduler = scheduler  # 将WarmupCosineScheduler实例赋给step_scheduler变量，传入train_one_epoch

    for epoch in range(1, config['epochs'] + 1):  # 遍历每个训练轮次（range(1, epochs+1)产生1,2,...,epochs）
        epoch_start = time.time()  # 记录当前epoch的开始时间戳（用于计算本epoch耗时）

        # 【训练一个epoch】
        # step_scheduler参数：如果是Warmup则传入调度器（在每batch后更新lr），否则传None（不更新）
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE,  # 基础参数
            clip_grad=1.0,                                     # 梯度裁剪阈值为1.0（常用值，适用于大多数场景）
            is_transformer=is_transformer,                     # 是否Transformer（影响输入格式）
            scaler=scaler,                                     # 混合精度scaler（None则使用标准FP32训练）
            step_scheduler=step_scheduler                      # 步级学习率调度器（Warmup时每batch更新lr）
        )

        # 【验证集评估】
        # 每个epoch结束后在验证集上评估一次，用于：
        # 1. 监控训练进度和过拟合情况
        # 2. 作为学习率调度和早停的依据
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE, is_transformer)

        # 【测试集评估】
        # 同时在测试集上评估（注意：严格来说不应该用test set来选模型，这里是为了观察泛化曲线）
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE, is_transformer)

        # 【更新学习率】（epoch级别调度器在这里更新，步级调度器已在train_one_epoch内部更新）
        if use_warmup:
            # Warmup调度器已在train_one_epoch的每个batch中通过step_scheduler.step()更新
            # 这里只需读取当前的学习率用于日志记录
            current_lr = scheduler.get_lr()
        else:
            # ReduceLROnPlateau是epoch级调度器：根据验证损失决定是否降低学习率
            scheduler.step(val_loss)  # 传入验证损失，如果比历史最优没改善则计数，达到patience就衰减lr
            current_lr = optimizer.param_groups[0]['lr']  # 从优化器读取更新后的学习率

        epoch_time = time.time() - epoch_start  # 计算本epoch的总耗时（秒）

        # 【记录历史指标】
        history['train_loss'].append(train_loss)  # 追加本epoch的训练损失
        history['val_loss'].append(val_loss)  # 追加验证损失
        history['val_accuracy'].append(val_acc)  # 追加验证准确率
        history['test_loss'].append(test_loss)  # 追加测试损失
        history['test_accuracy'].append(test_acc)  # 追加测试准确率
        history['epoch_time'].append(epoch_time)  # 追加耗时
        history['learning_rates'].append(current_lr)  # 追加当前学习率

        # 【打印训练日志】
        # 格式化的单行输出，包含该epoch的所有关键指标，便于实时监控训练进展
        print(f"Epoch {epoch:2d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}% | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")

        # 【早停判断逻辑】
        if val_loss < best_val_loss:  # 如果本epoch的验证损失创历史新低（比之前所有epoch都好）
            best_val_loss = val_loss  # 更新最佳验证损失记录
            patience_counter = 0  # 重置耐心计数器（从0开始重新计数）
            best_model_state = model.state_dict().copy()
            # 深拷贝当前模型的所有参数状态（state_dict是 OrderedDict[str, Tensor]）
            # .copy()确保后续模型继续训练修改参数时，这份快照不会被影响
            torch.save(model.state_dict(),
                       os.path.join(config['output_dir'], f'{model_name}_best.pt'))
            # 将最佳模型参数保存到磁盘文件（.pt格式是PyTorch的标准序列化格式）
            # 文件名包含模型名，便于区分不同模型的最佳检查点
        else:
            # 验证损失没有改善
            patience_counter += 1  # 耐心计数器+1
            if patience_counter >= early_stop_patience:  # 连续early_stop_patience个epoch都没有改善
                print(f"早停触发！验证损失在{early_stop_patience}个epoch内未改善")
                # 打印早停提示并终止训练循环（break跳出for epoch循环）
                break

    # 【加载最佳模型】
    if best_model_state is not None:  # 如果之前保存过最佳模型状态（只要至少跑了1个epoch就会非None）
        model.load_state_dict(best_model_state)
        # 用保存的最佳参数恢复模型（覆盖最后一次epoch可能已经过拟合的参数）

    # 【最终测试集评估】
    # 使用最佳模型参数（而不是最后一个epoch的参数）在测试集上做最终评测
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, DEVICE, is_transformer)
    print(f"\n{model_name} 最终测试结果: Loss={final_test_loss:.4f}, Accuracy={final_test_acc*100:.2f}%")
    # 打印最终结果摘要（这是报告中最关键的指标之一）

    # 【保存训练历史】
    history['final_test_loss'] = final_test_loss  # 记录最终测试损失
    history['final_test_acc'] = final_test_acc  # 记录最终测试准确率
    history['param_count'] = param_count  # 记录参数量（用于三模型效率对比）
    history['best_val_loss'] = best_val_loss  # 记录最佳验证损失（用于对比表格）

    with open(os.path.join(config['output_dir'], f'{model_name}_history.json'), 'w') as f:
        json.dump(history, f, indent=2)  # 将完整训练历史序列化为JSON文件保存（indent=2美化格式便于阅读）

    return history  # 返回历史字典供主程序做可视化和对比分析


# ==============================================================================
# 第四部分：可视化与对比分析
# ==============================================================================


def plot_three_model_curves(histories, model_names, output_dir):
    """
    绘制三模型训练曲线对比图（2×2布局的子图）

    四个子图分别展示：
    1. 训练损失曲线（Training Loss）—— 观察收敛速度和稳定性
    2. 验证损失曲线（Validation Loss）—— 观察过拟合情况（训练损失↓但验证损失↑=过拟合）
    3. 测试准确率曲线（Test Accuracy）—— 观察泛化能力的演变
    4. 验证准确率曲线（Validation Accuracy）—— 辅助判断模型选择时机

    Args:
        histories: 包含三个模型训练历史的列表 [hist_orig, hist_improved, hist_tf]
        model_names: 三个模型的名称列表 ["Original LSTM", "Improved LSTM", "Transformer"]
        output_dir: 图片保存的目录路径
    """
    colors = ['blue', 'red', 'green']  # 三种颜色分别对应三个模型（蓝=Original, 红=Improved, 绿=Transformer）
    markers = ['o', 's', '^']  # 三种标记样式（圆圈=Original, 方块=Improved, 三角=Transformer）

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    # 创建2行2列的子图布局，总画布大小14×10英寸

    # 定义四个子图的绘制配置：(数据键名, 子图标题, Y轴标签, 是否为准确率需要×100)
    plot_configs = [
        ('train_loss', 'Training Loss Comparison', 'Loss'),                           # 左上：训练损失
        ('val_loss', 'Validation Loss Comparison', 'Loss'),                           # 右上：验证损失
        ('test_accuracy', 'Test Accuracy Comparison', 'Accuracy (%)', True),          # 左下：测试准确率（百分制）
        ('val_accuracy', 'Validation Accuracy Comparison', 'Accuracy (%)', True),     # 右下：验证准确率（百分制）
    ]

    for idx, (key, title, ylabel, *is_acc) in enumerate(plot_configs):  # 遍历四个绘图配置
        ax = axes[idx // 2, idx % 2]  # 根据idx定位子图位置：//2决定行号，%2决定列号
        for i, (history, name) in enumerate(zip(histories, model_names)):  # 同时遍历三个模型的历史和名称
            epochs = range(1, len(history[key]) + 1)  # X轴：epoch编号（1到实际训练轮数）
            values = [v * 100 for v in history[key]] if is_acc else history[key]
            # Y轴值：如果是准确率则×100转为百分比（0.85→85）；损失值保持原样
            ax.plot(epochs, values, color=colors[i], marker=markers[i],
                    label=name, markersize=4)  # 绘制折线图：指定颜色、标记样式、图例名称、标记大小
        ax.set_xlabel('Epoch')  # 设置X轴标签
        ax.set_ylabel(ylabel)  # 设置Y轴标签
        ax.set_title(title)  # 设置子图标题
        ax.legend()  # 显示图例（区分三条线的含义）
        ax.grid(True, alpha=0.3)  # 显示网格线，透明度0.3（淡灰色网格辅助读数但不喧宾夺主）

    plt.tight_layout()  # 自动调整子图间距，防止标签重叠或被裁剪
    plt.savefig(os.path.join(output_dir, 'three_model_training_curves.png'), dpi=150)
    # 保存图片为PNG格式，dpi=150（每英寸150像素，兼顾清晰度和文件大小）
    plt.close()  # 关闭图形对象释放内存（防止大量图片累积导致内存泄漏）
    print(f"三模型训练曲线对比图已保存: {output_dir}/three_model_training_curves.png")


def plot_learning_rate_three(histories, model_names, output_dir):
    """
    绘制三模型学习率变化对比图

    展示三种模型在训练过程中的学习率调度策略差异：
    - Original LSTM & Improved LSTM：使用ReduceLROnPlateau（阶梯式下降）
    - Transformer：使用Warmup+Cosine（先升后降的平滑曲线）

    使用对数坐标(Y轴log scale)能更清楚地展示学习率的数量级变化

    Args:
        histories: 三个模型的训练历史列表
        model_names: 三个模型的名称列表
        output_dir: 图片保存目录
    """
    colors = ['blue', 'red', 'green']  # 三种颜色
    markers = ['o', 's', '^']  # 三种标记

    fig, ax = plt.subplots(figsize=(10, 5))  # 创建单子图，尺寸10×5英寸
    for i, (history, name) in enumerate(zip(histories, model_names)):
        epochs = range(1, len(history['learning_rates']) + 1)  # X轴：epoch编号
        ax.plot(epochs, history['learning_rates'], color=colors[i],
                marker=markers[i], label=name, markersize=4)  # 绘制学习率曲线

    ax.set_xlabel('Epoch')  # X轴标签
    ax.set_ylabel('Learning Rate')  # Y轴标签
    ax.set_title('Learning Rate Schedule Comparison')  # 图表标题
    ax.legend()  # 显示图例
    ax.grid(True, alpha=0.3)  # 显示网格
    ax.set_yscale('log')  # Y轴使用对数刻度：学习率跨越几个数量级（1e-3~1e-6），线性坐标下小值几乎不可见

    plt.tight_layout()  # 自动调整布局
    plt.savefig(os.path.join(output_dir, 'three_model_lr_comparison.png'), dpi=150)  # 保存图片
    plt.close()  # 释放图形内存
    print(f"三模型学习率对比图已保存: {output_dir}/three_model_lr_comparison.png")


def plot_model_structure_three(output_dir):
    """
    绘制三模型网络结构对比示意图（纯可视化展示，不涉及数据计算）

    三个子图并排展示各模型的层级结构和关键改进点：
    - 左图：Original LSTM（浅蓝色）—— 最简基线架构
    - 中图：Improved LSTM / BiLSTM（浅绿色）—— 引入多项改进
    - 右图：Transformer（浅橙色）—— 全新架构范式

    每个子图用矩形框表示层，箭头表示数据流，右侧标注优缺点/改进点

    Args:
        output_dir: 图片保存目录
    """
    fig, axes = plt.subplots(1, 3, figsize=(20, 9))  # 1行3列布局，大画布20×9以容纳详细的结构标注

    # ---- 左图：原始LSTM ----
    ax = axes[0]
    ax.set_xlim(0, 10)  # 设置X轴范围为0-10（坐标系单位）
    ax.set_ylim(0, 10)  # 设置Y轴范围为0-10
    ax.set_title('Original LSTM', fontsize=13, fontweight='bold')  # 子图标题：粗体加大字号

    # 定义原始LSTM的三层结构：(中心X坐标, 中心Y坐标, 层名称描述)
    layers = [
        (5, 8.5, 'Embedding\n(随机初始化)'),  # 词嵌入层：随机初始化，无预训练知识
        (5, 6.5, 'LSTM\n(1层, 单向)'),         # LSTM编码器：单层单向，容量有限
        (5, 4.5, 'Linear\n(100→2)')            # 分类器：简单的单层全连接
    ]
    for x, y, text in layers:  # 遍历每层绘制矩形框和文字
        rect = plt.Rectangle((x-2.5, y-0.7), 5, 1.4, fill=True,  # 创建矩形：左下角坐标，宽5，高1.4
                              facecolor='lightblue', edgecolor='black', linewidth=1.5)  # 浅蓝填充，黑色边框
        ax.add_patch(rect)  # 将矩形添加到坐标系
        ax.text(x, y, text, ha='center', va='center', fontsize=10)  # 在矩形中心添加文字描述

    # 绘制层间箭头（数据流向）
    ax.annotate('', xy=(5, 7.8), xytext=(5, 7.2),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))  # Embedding→LSTM的箭头
    ax.annotate('', xy=(5, 5.8), xytext=(5, 5.2),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))  # LSTM→Linear的箭头

    # 标注原始LSTM的缺陷（红色文字，位于右侧）
    defects = [(8.5, 8.5, 'x 无预训练', 'red'), (8.5, 6.5, 'x 单向', 'red'), (8.5, 4.5, 'x 简单分类器', 'red')]
    for x, y, text, color in defects:
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color)  # 在指定位置绘制缺陷描述

    ax.axis('off')  # 隐藏坐标轴线（这是示意图不需要坐标轴）

    # ---- 中图：改良BiLSTM ----
    ax = axes[1]
    ax.set_xlim(0, 10)  # 重设坐标范围
    ax.set_ylim(0, 10)
    ax.set_title('Improved LSTM (BiLSTM)', fontsize=13, fontweight='bold')

    # 定义改良LSTM的六层结构（比原始多了Dropout、双向、池化、深层分类器）
    layers = [
        (5, 9.0, 'Embedding\n(GloVe预训练)'),  # 预训练词向量：提供丰富的语义先验
        (5, 7.5, 'Dropout(0.5)'),              # 嵌入后Dropout：正则化
        (5, 5.8, 'BiLSTM\n(2层, 双向)'),        # 双向双层LSTM：更强的序列建模能力
        (5, 4.0, 'Max Pooling'),                # 全局最大池化：聚合时序信息
        (5, 2.5, 'Dropout(0.5)'),              # 第二处Dropout：进一步正则化
        (5, 1.0, 'FC→ReLU→Dropout→FC')         # 深层分类器：更好的决策边界学习能力
    ]
    for x, y, text in layers:
        rect = plt.Rectangle((x-2.5, y-0.6), 5, 1.2, fill=True,  # 矩形稍窄一点（高度1.2以容纳更多层）
                              facecolor='lightgreen', edgecolor='black', linewidth=1.5)  # 浅绿色填充
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=9)

    # 绘制五条连接箭头（六层之间有五个间隔）
    for y_from, y_to in [(8.4, 8.1), (6.9, 6.4), (5.2, 4.6), (3.4, 3.1), (1.9, 1.6)]:
        ax.annotate('', xy=(5, y_from), xytext=(5, y_to),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))  # 每条箭头连接相邻两层

    # 标注改进优势（绿色加粗文字）
    improvements = [(8.8, 9.0, 'GloVe 300d', 'green'), (8.8, 7.5, '防过拟合', 'green'),
                    (8.8, 5.8, '双向语义', 'green'), (8.8, 4.0, '全局信息', 'green'),
                    (8.8, 2.5, '防过拟合', 'green'), (8.8, 1.0, '深层分类器', 'green')]
    for x, y, text, color in improvements:
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color, fontweight='bold')

    ax.axis('off')

    # ---- 右图：Transformer ----
    ax = axes[2]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title('Transformer', fontsize=13, fontweight='bold')

    # 定义Transformer的六层结构
    layers = [
        (5, 9.2, 'Embedding(GloVe)\n+ 线性投影(300→256)'),  # 嵌入+投影：将GloVe适配到d_model空间
        (5, 7.6, '位置编码\n(正弦编码)'),                     # 正弦位置编码：注入序列位置信息
        (5, 5.8, 'Transformer Encoder\n×4层'),               # 四层编码器堆叠：核心的自注意力+FFN
        (5, 4.2, 'Layer Norm'),                             # 输出归一化：稳定数值分布
        (5, 2.6, '平均池化\n(忽略padding)'),                  # Mean Pooling：聚合全局表示
        (5, 1.0, 'FC→GELU→Dropout→FC')                      # GELU分类器：平滑激活函数
    ]
    for x, y, text in layers:
        rect = plt.Rectangle((x-2.5, y-0.6), 5, 1.2, fill=True,
                              facecolor='moccasin', edgecolor='black', linewidth=1.5)  # 杏色/浅橙色填充
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=8.5)  # 字体稍小以容纳更长描述

    # 绘制五条连接箭头
    for y_from, y_to in [(8.6, 8.2), (7.0, 6.4), (5.2, 4.8), (3.6, 3.2), (2.0, 1.6)]:
        ax.annotate('', xy=(5, y_from), xytext=(5, y_to),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # 标注Transformer的技术优势（橙色加粗文字）
    tf_notes = [(8.8, 9.2, 'GloVe+投影', 'darkorange'), (8.8, 7.6, '位置感知', 'darkorange'),
                (8.8, 5.8, '自注意力', 'darkorange'), (8.8, 4.2, '稳定训练', 'darkorange'),
                (8.8, 2.6, '并行计算', 'darkorange'), (8.8, 1.0, 'GELU激活', 'darkorange')]
    for x, y, text, color in tf_notes:
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color, fontweight='bold')

    ax.axis('off')

    plt.tight_layout()  # 自动调整三个子图的间距
    plt.savefig(os.path.join(output_dir, 'three_model_structure_comparison.png'), dpi=150)  # 保存结构对比图
    plt.close()
    print(f"三模型结构对比图已保存: {output_dir}/three_model_structure_comparison.png")


def plot_performance_bar_three(histories, model_names, output_dir):
    """
    绘制三模型关键性能指标的柱状图对比（2×2布局）

    四个柱状图分别展示：
    1. 测试准确率（越高越好）
    2. 测试损失（越低越好）
    3. 参数量（衡量模型复杂度和计算成本）
    4. 训练总时间（衡量训练效率）

    每个柱子上方标注具体数值，一目了然

    Args:
        histories: 三个模型的训练历史列表
        model_names: 三个模型的名称列表
        output_dir: 图片保存目录
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))  # 2×2子图布局
    colors = ['steelblue', 'forestgreen', 'darkorange']  # 三种专业配色：钢蓝、森林绿、暗橙色

    # ========== 子图1：测试准确率 ==========
    accs = [h['final_test_acc'] * 100 for h in histories]
    # 从每个模型历史中提取最终测试准确率并转为百分比（0.8523 → 85.23）
    axes[0, 0].bar(model_names, accs, color=colors)  # 绑制柱状图：X轴为模型名，Y轴为准确率
    axes[0, 0].set_ylabel('Accuracy (%)')  # Y轴标签
    axes[0, 0].set_title('Test Accuracy')  # 子图标题
    for i, v in enumerate(accs):  # 遍历每个柱子的值
        axes[0, 0].text(i, v + 0.5, f'{v:.2f}%', ha='center', fontweight='bold')
        # 在柱顶上方0.5单位处标注数值，居中对齐，加粗字体
    axes[0, 0].grid(True, alpha=0.3, axis='y')  # 仅显示Y轴方向的网格线

    # ========== 子图2：测试损失 ==========
    losses = [h['final_test_loss'] for h in histories]  # 提取最终测试损失
    axes[0, 1].bar(model_names, losses, color=colors)  # 绑制柱状图
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Test Loss')
    for i, v in enumerate(losses):
        axes[0, 1].text(i, v + 0.005, f'{v:.4f}', ha='center', fontweight='bold')  # 标注损失值（4位小数）
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # ========== 子图3：参数量 ==========
    params = [h['param_count'] / 1e6 for h in histories]
    # 参数量通常很大（百万级），除以1e6转为"百万"为单位显示（1234567 → 1.23）
    axes[1, 0].bar(model_names, params, color=colors)
    axes[1, 0].set_ylabel('Parameters (M)')
    axes[1, 0].set_title('Trainable Parameters')
    for i, v in enumerate(params):
        axes[1, 0].text(i, v + 0.05, f'{v:.2f}M', ha='center', fontweight='bold')  # 标注参数量（百万单位，2位小数）
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # ========== 子图4：训练总时间 ==========
    times = [sum(h['epoch_time']) for h in histories]
    # 将每个epoch的耗时列表求和，得到总训练时间（秒）
    axes[1, 1].bar(model_names, times, color=colors)
    axes[1, 1].set_ylabel('Time (s)')
    axes[1, 1].set_title('Total Training Time')
    for i, v in enumerate(times):
        axes[1, 1].text(i, v + 10, f'{v:.1f}s', ha='center', fontweight='bold')  # 标注总时间（秒，1位小数）
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'three_model_performance_bar.png'), dpi=150)  # 保存柱状图
    plt.close()
    print(f"三模型性能柱状图已保存: {output_dir}/three_model_performance_bar.png")


def print_comparison_table_three(histories, model_names):
    """
    打印三模型量化对比表格（纯文本格式，适合终端查看）

    表格包含8个关键维度的对比指标：
    - 测试准确率、测试损失、最佳验证损失：性能指标
    - 参数量：模型复杂度
    - 训练总时间、训练轮数、平均每epoch时间：效率指标
    - 最高验证准确率：模型选择参考

    此外还计算Transformer相对于Improved LSTM的提升幅度

    Args:
        histories: 三个模型的训练历史列表 [hist_orig, hist_improved, hist_tf]
        model_names: 三个模型的名称列表

    Returns:
        comparison: 对比结果字典（各指标名称→三个模型对应的值列表），供后续JSON保存
    """
    print("\n" + "=" * 90)  # 打印分隔线
    print("                         三模型性能量化对比表")  # 表格标题
    print("=" * 90)

    # 构建表头：第一列为指标名，后面三列分别为三个模型的值
    header = f"{'指标':<25}"  # 第一列表头："指标"，左对齐，占25个字符宽度
    for name in model_names:
        header += f" {name:<22}"  # 每个模型名占22个字符宽度，左对齐
    print(header)  # 打印表头行
    print("-" * 90)  # 打印表头下方的分隔线

    rows = {}  # 创建字典用于存储所有对比数据（后续return用）

    # ---------- 行1：测试准确率 ----------
    accs = [h['final_test_acc'] * 100 for h in histories]  # 提取三个模型的最终测试准确率（百分比）
    row = f"{'测试准确率(%)':<25}"  # 行首：指标名称
    for v in accs:
        row += f" {v:<22.2f}"  # 拼接每个模型的值（2位小数，22字符宽左对齐）
    print(row)  # 打印该行
    rows['test_accuracy'] = accs  # 存储到结果字典

    # ---------- 行2：测试损失 ----------
    losses = [h['final_test_loss'] for h in histories]  # 提取最终测试损失
    row = f"{'测试损失':<25}"
    for v in losses:
        row += f" {v:<22.4f}"  # 4位小数（损失值通常很小需要较高精度）
    print(row)
    rows['test_loss'] = losses

    # ---------- 行3：最佳验证损失 ----------
    best_vals = [h['best_val_loss'] for h in histories]  # 提取训练过程中的最佳验证损失
    row = f"{'最佳验证损失':<25}"
    for v in best_vals:
        row += f" {v:<22.4f}"
    print(row)
    rows['best_val_loss'] = best_vals

    # ---------- 行4：可训练参数量 ----------
    params = [h['param_count'] for h in histories]  # 提取参数总量
    row = f"{'可训练参数量':<25}"
    for v in params:
        row += f" {v:<22,}"  # 千分位格式化（1234567 → "1,234,567"）
    print(row)
    rows['param_count'] = params

    # ---------- 行5：训练总时间 ----------
    times = [sum(h['epoch_time']) for h in histories]  # 所有epoch耗时求和
    row = f"{'训练总时间(秒)':<25}"
    for v in times:
        row += f" {v:<22.1f}"  # 1位小数（秒级精度足够）
    print(row)
    rows['training_time'] = times

    # ---------- 行6：训练轮数 ----------
    epochs_list = [len(h['train_loss']) for h in histories]
    # 实际训练轮数可能小于配置的epochs（如果触发了早停）
    row = f"{'训练轮数':<25}"
    for v in epochs_list:
        row += f" {v:<22}"  # 整数不加小数
    print(row)
    rows['epochs'] = epochs_list

    # ---------- 行7：最高验证准确率 ----------
    best_val_accs = [max(h['val_accuracy']) * 100 for h in histories]
    # max()找验证准确率列表中的最高值（不一定在最后一个epoch）
    row = f"{'最高验证准确率(%)':<25}"
    for v in best_val_accs:
        row += f" {v:<22.2f}"
    print(row)
    rows['best_val_accuracy'] = best_val_accs

    # ---------- 行8：平均每epoch时间 ----------
    avg_times = [sum(h['epoch_time']) / len(h['epoch_time']) for h in histories]
    # 总时间 ÷ epoch数 = 平均每个epoch的耗时（反映单次迭代的效率）
    row = f"{'平均每epoch时间(秒)':<25}"
    for v in avg_times:
        row += f" {v:<22.1f}"
    print(row)
    rows['avg_epoch_time'] = avg_times

    print("=" * 90)  # 表格底部结束线

    # 【附加分析】：计算Transformer相对于改良LSTM的提升幅度
    if len(histories) >= 3:  # 确保有至少三个模型（Original/Improved/Transformer）
        tf_acc = histories[2]['final_test_acc'] * 100  # Transformer的最终测试准确率
        lstm_acc = histories[1]['final_test_acc'] * 100  # Improved LSTM的最终测试准确率
        tf_loss = histories[2]['final_test_loss']  # Transformer的最终测试损失
        lstm_loss = histories[1]['final_test_loss']  # Improved LSTM的最终测试损失
        print(f"\nTransformer vs Improved LSTM:")  # 打印对比分析标题
        print(f"  准确率提升: {tf_acc - lstm_acc:+.2f}%")  # +号表示正提升，-号表示退步
        print(f"  损失变化: {tf_loss - lstm_loss:+.4f}")  # 负值表示损失降低（好事）
        # 参数效率 = 准确率(%) / 参数量(百万)：衡量单位参数带来的性能回报
        print(f"  参数效率(准确率/参数量M): "
              f"Transformer={tf_acc/(histories[2]['param_count']/1e6):.1f}%, "
              f"BiLSTM={lstm_acc/(histories[1]['param_count']/1e6):.1f}%")

    return rows  # 返回所有对比数据供主函数保存为JSON


# ==============================================================================
# 第五部分：主函数
# ==============================================================================


def main():
    """
    主函数：协调整个三模型对比实验的完整流程

    执行步骤：
    1. 加载数据（预处理 + 划分 + 构建DataLoader）
    2. 创建三个模型实例（Original LSTM / Improved LSTM / Transformer）
    3. 依次训练三个模型（各自独立的优化策略）
    4. 量化对比分析（打印对比表格）
    5. 生成可视化图表（训练曲线/学习率/结构图/柱状图）
    6. 保存所有结果

    Returns:
        orig_history: 原始LSTM的训练历史字典
        improved_history: 改良LSTM的训练历史字典
        tf_history: Transformer的训练历史字典
        comparison: 三模型对比结果字典
    """
    print("=" * 70)
    print("    Transformer情感分析 - 三模型对比实验")
    print("    Original LSTM vs Improved LSTM vs Transformer")
    print("=" * 70)
    # 打印项目标题横幅，清晰标识实验内容和目的

    # ==================== 步骤1：加载数据 ====================
    print("\n[步骤1] 加载数据...")
    train_loader, val_loader, test_loader, word2idx, idx2word, embedding_matrix = load_data(CONFIG)
    # 调用load_data函数执行完整的数据流水线，返回六个数据产物
    vocab_size = len(word2idx)  # 获取词汇表实际大小（可能小于20000，取决于训练集中独立词的数量）
    print(f"数据加载完成! 词汇表大小: {vocab_size}")

    # ==================== 步骤2：创建原始LSTM模型 ====================
    print("\n[步骤2] 创建原始LSTM模型...")
    orig_model = OriginalLSTM(
        hidden_size=100,        # LSTM隐藏层维度=100（较小的值，体现基线模型的简单性）
        embedding_dim=300,      # 词嵌入维度=300（与GloVe一致，但此处会用随机初始化）
        vocab_size=vocab_size   # 词汇表大小（决定Embedding层的行数）
    )

    # ==================== 步骤3：创建改良LSTM模型 ====================
    print("\n[步骤3] 创建改良LSTM模型...")
    improved_model = ImprovedLSTM(
        hidden_size=128,                   # LSTM隐藏层维度=128（比原始大，增加模型容量）
        embedding_dim=300,                 # 词嵌入维度=300
        vocab_size=vocab_size,             # 词汇表大小
        num_layers=2,                      # 2层堆叠（增加深度以学习更复杂的特征）
        dropout=0.5,                       # 高Dropout率（深度NLP模型的标准配置）
        bidirectional=True,                # 启用双向（同时捕获前向和后向上下文）
        embedding_matrix=embedding_matrix, # 传入GloVe预训练嵌入矩阵
        freeze_embeddings=False            # 不冻结词向量（允许fine-tune以适配任务）
    )

    # ==================== 步骤4：创建Transformer模型 ====================
    print("\n[步骤4] 创建Transformer模型...")
    transformer_model = TransformerSentiment(
        vocab_size=vocab_size,                                          # 词汇表大小
        embedding_dim=300,                                              # GloVe嵌入维度
        d_model=CONFIG['transformer_d_model'],                          # Transformer内部维度=256
        nhead=CONFIG['transformer_nhead'],                              # 注意力头数=8（每个头32维）
        num_layers=CONFIG['transformer_num_layers'],                    # 编码器层数=4
        dim_feedforward=CONFIG['transformer_dim_feedforward'],          # FFN中间维度=512
        dropout=CONFIG['transformer_dropout'],                          # Dropout率=0.3
        max_seq_len=CONFIG['max_seq_len'],                              # 最大序列长度=50
        embedding_matrix=embedding_matrix,                              # GloVe嵌入矩阵
        freeze_embeddings=False,                                        # 不冻结（允许微调）
        pooling='mean'                                                  # 使用平均池化（忽略padding位置）
    )

    # ==================== 步骤5：训练原始LSTM模型 ====================
    print("\n[步骤5] 训练原始LSTM模型...")
    orig_history = train_model(
        orig_model, train_loader, val_loader, test_loader,  # 数据相关参数
        CONFIG, model_name="original_lstm",                  # 配置和模型名
        is_transformer=False,                                # 标记为非Transformer（LSTM格式）
        use_warmup=False,                                    # 不使用Warmup（LSTM用ReduceLROnPlateau即可）
        use_label_smoothing=False,                           # 不使用标签简化（基线保持简洁）
        use_amp=False                                        # 不使用混合精度（基线用标准FP32）
    )

    # ==================== 步骤6：训练改良LSTM模型 ====================
    print("\n[步骤6] 训练改良LSTM模型...")
    improved_history = train_model(
        improved_model, train_loader, val_loader, test_loader,
        CONFIG, model_name="improved_lstm",
        is_transformer=False,                                # 同样是非Transformer
        use_warmup=False, use_label_smoothing=False, use_amp=False  # 同样不使用高级优化（公平对比基线）
    )

    # ==================== 步骤7：训练Transformer模型 ====================
    print("\n[步骤7] 训练Transformer模型（含优化策略）...")
    tf_history = train_model(
        transformer_model, train_loader, val_loader, test_loader,
        CONFIG, model_name="transformer",
        is_transformer=True,                                  # 标记为Transformer（影响输入格式和lr策略）
        use_warmup=True,                                      # 启用Warmup+余弦退火（Transformer的最佳实践）
        use_label_smoothing=True,                             # 启用标签平滑（防止过拟合）
        use_amp=CONFIG['use_amp']                             # 启用混合精度训练（加速并省显存）
    )

    # ==================== 步骤8：三模型量化对比分析 ====================
    print("\n[步骤8] 三模型量化对比分析...")
    histories = [orig_history, improved_history, tf_history]  # 将三个模型的历史记录组装成列表
    model_names = ['Original LSTM', 'Improved LSTM', 'Transformer']  # 定义模型显示名称
    comparison = print_comparison_table_three(histories, model_names)
    # 调用对比表格打印函数，同时获取返回的对比数据字典

    # ==================== 步骤9：生成可视化图表 ====================
    print("\n[步骤9] 生成可视化图表...")
    plot_three_model_curves(histories, model_names, CONFIG['output_dir'])  # 绑制四合一训练曲线对比图
    plot_learning_rate_three(histories, model_names, CONFIG['output_dir'])  # 绑制学习率调度对比图
    plot_model_structure_three(CONFIG['output_dir'])  # 绑制三模型结构示意图
    plot_performance_bar_three(histories, model_names, CONFIG['output_dir'])  # 绑制性能柱状图

    # 保存对比结果为JSON文件（方便后续分析或不运行代码直接查看结果）
    with open(os.path.join(CONFIG['output_dir'], 'three_model_comparison.json'), 'w') as f:
        json.dump(comparison, f, indent=2)  # 序列化为带缩进的JSON

    print("\n实验完成！所有结果已保存到:", CONFIG['output_dir'])  # 结束提示

    return orig_history, improved_history, tf_history, comparison
    # 返回四个结果供if __name__ == '__main__'块接收（也可用于交互式环境中的后续分析）


# ==================== 程序入口 ====================
if __name__ == "__main__":
    # Python惯用法：__name__在直接运行脚本时为'__main__'，在被import时为模块名
    # 这样设计的意义：导入此模块时不会自动运行训练（方便from xxx import某函数），直接运行时才执行main()
    orig_history, improved_history, tf_history, comparison = main()
    # 调用主函数启动整个实验流程，并用四个变量接收返回值（虽然在脚本结束时不再使用，但保持接口一致性）
