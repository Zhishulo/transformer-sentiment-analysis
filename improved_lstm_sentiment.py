# ==============================================================================
# LSTM情感分析 - 原始模型与改良模型对比实验
# ==============================================================================
# 【项目简介】
# 这个程序用LSTM（长短期记忆网络）来做"情感分析"任务：
#   输入一条Twitter推文 → 模型判断它是"正面"还是"负面"的
#
# 【数据集】Sentiment140 —— 160万条Twitter推文，标签为0(负面)或4(正面)
#
# 【实验目标】
# 对比"原始LSTM模型"和"改良LSTM模型"的性能差异
# 改良要点: 双向LSTM + 多层结构 + Dropout正则化 + 预训练GloVe词向量
#           + 梯度裁剪 + 学习率调度 + 早停机制 + 修复原始代码Bug
# ==============================================================================


# ======================== 第0步：导入工具包 ========================
# 这些import语句就是在"引入工具"，类似于做菜前先把锅碗瓢盆摆出来

import warnings
warnings.filterwarnings("ignore")  # 忽略警告信息，让输出更干净；原理：设置warnings模块的过滤器，匹配所有警告类别并执行'ignore'动作

import os          # 操作系统接口：用来创建文件夹、拼接文件路径等
import time        # 计时器：记录每个epoch训练花了多少秒
import json        # JSON读写：把训练结果保存成JSON文件，方便后续分析
import pandas as pd  # 数据处理库：用来读取CSV文件、处理表格数据
import numpy as np   # 数值计算库：用来做矩阵运算、生成随机数等
import matplotlib.pyplot as plt  # 绑图库：画训练曲线、柱状图等
from collections import Counter  # 计数器：统计每个单词出现了多少次

import torch           # PyTorch核心库：深度学习框架
import torch.nn as nn  # 神经网络模块：包含了各种层（Embedding、LSTM、Linear等）
from torch import optim  # 优化器模块：包含了Adam、SGD等优化算法
from torch.utils.data import Dataset, DataLoader  # 数据加载工具

# 设置matplotlib的中文字体（否则图表中的中文会显示为方块）
# rcParams是matplotlib的全局配置字典，'font.sans-serif'指定无衬线字体族
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 按优先级尝试SimHei(黑体)、微软雅黑、DejaVu Sans
plt.rcParams['axes.unicode_minus'] = False  # 让负号正常显示；原因：matplotlib默认用Unicode减号，与中文字体冲突时会显示异常


# ======================== 全局配置 ========================
# 这里定义了整个程序用到的所有"超参数"（就是需要人工设定的参数）
# 如果想调整实验，改这里就行，不用到处找

# 【设备选择】如果有NVIDIA显卡(GPU)就用GPU加速，否则用CPU
# GPU训练速度快10-50倍，但需要安装CUDA版本的PyTorch
# torch.cuda.is_available()检测系统是否有可用的CUDA GPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # 条件表达式：有GPU选'cuda'，否则选'cpu'
print(f"使用设备: {DEVICE}")  # 打印当前使用的计算设备，方便确认是否成功启用GPU

# 超参数配置字典
CONFIG = {
    'vocab_size': 20000,       # 词汇表大小：只保留出现频率最高的2万个单词；原因：太大的词汇表会导致Embedding层参数过多、训练变慢
    'embedding_dim': 300,      # 词嵌入维度：每个单词用多长的向量表示（300维，与GloVe一致）；必须和GloVe维度匹配才能加载预训练权重
    'max_seq_len': 50,         # 最大序列长度：每条推文最多保留50个单词，多的截断，少的补0；推文通常较短，50足够覆盖大部分内容
    'batch_size': 128,         # 批大小：每次同时处理128条推文（CPU运行适当减小）；较大的batch提高GPU利用率，但占内存更多
    'epochs': 10,              # 训练轮数：把全部训练数据过10遍；配合早停机制，实际可能不到10轮就停止
    'learning_rate': 0.001,    # 初始学习率：模型参数每次更新的步长；0.001是Adam优化器的常用默认值
    'max_samples': 200000,     # 最大使用样本数：CPU模式下只取20万条数据加速，设为None则用全部160万条
    'glove_path': './data/glove.6B.300d.txt',  # GloVe词向量文件路径；6B表示60亿词训练语料，300d表示300维
    'train_data_path': './data/train-processed.csv',  # 处理后的训练数据路径
    'raw_data_path': './data/training.1600000.processed.noemoticon.csv',  # 原始数据路径
    'output_dir': './results',  # 输出目录：所有结果（模型、图片、数据）都存这里
}

# 创建输出目录（如果已存在不会报错，exist_ok=True的意思就是"存在也OK"）
os.makedirs(CONFIG['output_dir'], exist_ok=True)  # exist_ok=True防止目录已存在时抛出FileExistsError


# ==============================================================================
# 第一部分：数据预处理
# ==============================================================================
# 【这一部分在做什么？】
# 原始数据是一条条推文文本，但神经网络只认识数字。
# 所以我们需要：
#   1. 把标签从 0/4 转成 0/1（负面0，正面1）
#   2. 把每条推文拆成单词，再根据词汇表转成数字索引
#   3. 让每条推文的长度一致（截断长的，补0给短的）
#   4. 划分训练集/验证集/测试集
# ==============================================================================


def prepare_train_data(raw_path, save_path):
    """
    读取原始数据，处理标签并保存为训练格式

    做了什么：原始CSV文件中，标签是0（负面）和4（正面），不方便直接用。
    这一步把4转成1，让标签变成标准的0/1二分类格式。

    Args:
        raw_path: 原始CSV文件的路径（160万条未处理的数据）
        save_path: 处理后的CSV保存路径
    """
    # 如果处理后的文件已经存在，就跳过，不用重复处理
    if os.path.exists(save_path):  # os.path.exists()检查文件是否存在
        print(f"训练数据已存在: {save_path}")  # 提示用户数据已就绪
        return  # 直接返回，不重复处理

    print("正在处理原始数据...")
    # 读取原始CSV文件
    # encoding="ISO-8859-1"：因为推文里有特殊字符，用UTF-8会报错
    # engine='python'：用Python引擎解析（处理大文件更稳定）
    # header=None：告诉pandas这个CSV没有表头（第一行就是数据）
    dataset = pd.read_csv(raw_path, encoding="ISO-8859-1", engine='python', header=None)  # 返回DataFrame对象

    # 把第0列的标签（0或4）转换为"分类变量"
    # astype('category')：让pandas把这列当成"类别"而不是普通数字
    dataset['sentiment_category'] = dataset[0].astype('category')  # 新增一列存储分类类型，便于后续编码

    # cat.codes：把分类变量转成数字编码
    # pandas会自动把两个类别按字母序编码，0->0, 4->1
    # 这样标签就变成了0(负面)和1(正面)
    dataset['sentiment'] = dataset['sentiment_category'].cat.codes  # cat.codes返回整数编码的Series

    # 保存处理后的数据（不含表头和行号）
    dataset.to_csv(save_path, header=None, index=None)  # header=None不写列名，index=None不写行号
    print(f"训练数据已保存: {save_path}")  # 提示保存成功


def build_vocab(texts, max_size=20000):
    """
    根据文本构建词汇表

    做了什么：把所有推文中出现过的单词统计一遍，按出现频率从高到低排列，
    保留前max_size-2个（留2个位置给<pad>和<unk>）。
    然后给每个单词分配一个数字编号（索引）。

    为什么要做：神经网络不能直接处理文字，必须把单词变成数字。
    词汇表就是"单词→数字"的对照表。

    Args:
        texts: 文本列表，每个元素是一条推文的字符串
        max_size: 词汇表最大大小（默认2万）

    Returns:
        word2idx: 字典，{"单词": 索引号}，例如 {"happy": 37, "sad": 108}
        idx2word: 字典，{索引号: "单词"}，是word2idx的反转
    """
    # Counter：一个计数器，可以统计每个单词出现了多少次
    counter = Counter()  # 创建空的计数器对象
    for text in texts:  # 遍历每条推文
        # text.split()：把字符串按空格切分成单词列表
        # counter.update()：把这些单词的计数都+1
        counter.update(text.split())  # 将切分出的单词列表传入，Counter自动累加每个词的计数

    # 创建词汇表字典
    # 前2个位置是特殊标记：
    #   <pad>（索引0）：填充标记，用于把短句子补齐到相同长度
    #   <unk>（索引1）：未知词标记，词汇表里没有的词统一用这个代替
    word2idx = {'<pad>': 0, '<unk>': 1}  # 初始化字典，0和1是保留索引

    # most_common(max_size - 2)：取出现频率最高的前(20000-2)=19998个词
    for word, _ in counter.most_common(max_size - 2):  # _表示丢弃计数值，只关心单词
        # len(word2idx)就是当前要分配的索引号（从2开始递增）
        word2idx[word] = len(word2idx)  # 利用字典当前长度作为新词的索引号，实现自动递增

    # 创建反转字典：索引→单词，方便以后把数字还原成文字
    idx2word = {idx: word for word, idx in word2idx.items()}  # 字典推导式，交换key和value
    return word2idx, idx2word  # 返回双向映射字典


def load_glove_embeddings(glove_path, word2idx, embedding_dim=300):
    """
    加载GloVe预训练词向量并构建词嵌入矩阵

    【什么是GloVe？】
    GloVe（Global Vectors for Word Representation）是一种"预训练词向量"。
    简单说，有人已经在超大规模语料上训练好了"每个单词→300维向量"的映射，
    这些向量包含了丰富的语义信息（比如"国王-男人+女人≈女王"）。
    使用预训练词向量相当于"站在巨人肩膀上"——模型从一开始就理解词义，
    不需要从零开始学习。

    做了什么：
    1. 读取GloVe文件（每行格式："单词 0.123 0.456 ... 0.789"，共300个浮点数）
    2. 构建一个矩阵 embedding_matrix，行=词汇表大小，列=300
    3. 对于词汇表中的每个词，如果GloVe里有就用它的向量，没有就随机初始化

    Args:
        glove_path: GloVe文件路径
        word2idx: 词汇表映射（{"单词": 索引}）
        embedding_dim: 词向量维度（300维，与GloVe一致）

    Returns:
        embedding_matrix: 词嵌入矩阵，形状为(词汇表大小, 300)
                          每一行就是对应单词的300维向量
    """
    print("正在加载GloVe词向量...")
    glove_embeddings = {}  # 先用一个字典临时存储所有GloVe词向量，key=单词, value=向量

    # 检查GloVe文件是否存在
    if not os.path.exists(glove_path):  # os.path.exists()检测路径是否存在
        print(f"警告: GloVe文件不存在({glove_path})，将使用随机初始化词向量")  # 提示降级方案
        return None  # 返回None，后面会改为随机初始化

    # 逐行读取GloVe文件
    # 文件格式：每行是 "单词 数值1 数值2 ... 数值300"
    # 总共约40万行，对应40万个单词
    with open(glove_path, 'r', encoding='utf-8') as f:  # 以UTF-8编码只读打开文件
        for line in f:  # 逐行迭代
            values = line.split()       # 按空格切分，返回列表：[单词, 数值1, 数值2, ..., 数值300]
            word = values[0]            # 第一个元素是单词字符串
            vector = np.asarray(values[1:], dtype='float32')  # 剩下的转成float32数组；np.asarray不复制数据，比array更高效
            if len(vector) == embedding_dim:  # 确保向量维度正确（有些词可能维度异常）
                glove_embeddings[word] = vector  # 只有维度正确才存入字典

    # 构建嵌入矩阵：行为词汇表中的每个词，列为300维向量
    vocab_size = len(word2idx)  # 获取词汇表的实际大小
    embedding_matrix = np.zeros((vocab_size, embedding_dim))  # 初始化为全0；形状=(20000, 300)

    # 遍历词汇表中的每个词
    found_count = 0  # 记录有多少个词在GloVe中找到了，用于计算覆盖率
    for word, idx in word2idx.items():  # 同时获取单词和其索引
        if word in glove_embeddings:  # 检查该词是否在GloVe字典中
            # 在GloVe中找到了这个词，直接用它的预训练向量
            embedding_matrix[idx] = glove_embeddings[word]  # 将预训练向量填入矩阵对应行
            found_count += 1  # 找到计数+1
        elif word == '<pad>':  # 特殊处理填充标记
            # <pad>是填充标记，用全0向量（表示"没有信息"）
            embedding_matrix[idx] = np.zeros(embedding_dim)  # 全0向量，初始化时已经是0，此处显式赋值表示意图
        else:  # GloVe中找不到的非特殊词
            # GloVe中没有这个词（比如拼写错误的词、网络用语等）
            # 用随机向量初始化，scale=0.6表示标准差为0.6的正态分布
            embedding_matrix[idx] = np.random.normal(scale=0.6, size=(embedding_dim,))  # 随机初始化保证未覆盖词也有合理的向量表示

    # 打印覆盖率信息
    print(f"GloVe词向量加载完成: {found_count}/{vocab_size} 个词找到了预训练向量 "
          f"({100*found_count/vocab_size:.1f}%)")  # :.1f保留1位小数显示百分比
    return embedding_matrix  # 返回形状为(vocab_size, 300)的NumPy矩阵


# ======================== 自定义数据集类 ========================

class SentimentDataset(Dataset):
    """
    情感分析数据集（继承自PyTorch的Dataset类）

    【为什么需要这个类？】
    PyTorch要求数据必须包装成Dataset类，才能用DataLoader高效地批量加载。
    这个类负责：
    - 在__getitem__中把"文本字符串"转成"数字索引序列"
    - 对过长的句子截断，对过短的句子补0
    - 把标签也转成PyTorch张量

    可以把这个类想象成一个"数据转换器"：
    输入："I love this movie" + 标签1
    输出：[24, 587, 12, 890, 0, 0, ..., 0] + tensor(1)
    """

    def __init__(self, texts, labels, word2idx, max_seq_len=50):
        """
        初始化数据集

        Args:
            texts: 文本列表，如 ["I love this", "I hate that", ...]
            labels: 标签列表，如 [1, 0, ...]（1=正面, 0=负面）
            word2idx: 词汇表映射，如 {"I": 24, "love": 587, ...}
            max_seq_len: 最大序列长度（默认50个单词）
        """
        self.texts = texts           # 保存文本列表引用
        self.labels = labels         # 保存标签列表引用
        self.word2idx = word2idx     # 保存词汇表映射引用
        self.max_seq_len = max_seq_len  # 保存最大长度，截断/填充时使用

    def __len__(self):
        """返回数据集大小（有多少条推文）"""
        return len(self.texts)  # 直接返回文本列表的长度

    def __getitem__(self, idx):
        """
        获取第idx条数据（DataLoader会自动调用这个方法）

        做了什么：
        1. 取出第idx条推文和标签
        2. 把推文拆成单词，每个单词查词汇表变成数字
        3. 如果推文超过50个词，截断；不到50个词，用0补齐
        4. 返回(数字序列, 标签)的元组
        """
        text = self.texts[idx]   # 取出第idx条推文字符串
        label = self.labels[idx] # 取出对应标签（0或1）

        # 第1步：把文本转成数字索引序列
        indices = []  # 初始化空的索引列表
        for word in text.split():          # 把推文按空格拆成单词列表
            if word in self.word2idx:      # 如果这个词在词汇表里
                indices.append(self.word2idx[word])  # 用它的索引号加入列表
            else:                          # 如果词不在词汇表里（低频词、拼写错误等）
                indices.append(self.word2idx['<unk>'])  # 用<unk>的索引1代替，保证所有词都能被编码

        # 第2步：截断或填充，让所有序列长度一致
        # 神经网络要求同一batch内所有序列长度相同，才能组成矩阵进行并行计算
        if len(indices) > self.max_seq_len:  # 如果序列长度超过最大限制
            # 超过50个词：只取前50个，后面的丢掉
            indices = indices[:self.max_seq_len]  # 列表切片，保留前max_seq_len个元素
        else:  # 序列长度不足
            # 不到50个词：用<pad>(索引0)补齐到50
            # 例如：[3, 15, 8] → [3, 15, 8, 0, 0, 0, ..., 0]（共50个数字）
            indices = indices + [self.word2idx['<pad>']] * (self.max_seq_len - len(indices))  # 用0填充到固定长度

        # 返回PyTorch张量格式的数据
        # LongTensor：整数张量（索引号和标签都是整数）
        # torch.LongTensor([label])[0]：把标量标签包装成张量再取回，确保返回的是0维张量而非Python int
        return torch.LongTensor(indices), torch.LongTensor([label])[0]  # 返回(序列张量, 标签张量)元组


def collate_fn(batch):
    """
    自定义批处理函数（DataLoader会把多个__getitem__的结果拼成batch）

    做了什么：把一个batch中的数据按序列长度排序（从长到短）。
    为什么要排序：RNN/LSTM按序列处理数据，同一batch内长度相近时计算效率更高。
    虽然本代码中所有序列已统一为max_seq_len，排序对效率影响不大，
    但保留这个函数是为了兼容未来可能使用变长序列的场景。

    Args:
        batch: 一个列表，每个元素是(__getitem__返回的元组)

    Returns:
        texts: 形状为(batch_size, seq_len)的张量
        labels: 形状为(batch_size,)的张量
    """
    # 按序列长度降序排列
    batch.sort(key=lambda x: len(x[0]), reverse=True)  # x[0]是序列张量，len()取其长度，reverse=True降序
    # 解压：把所有texts放一起，所有labels放一起
    texts, labels = zip(*batch)  # *batch解包元组列表，zip转置后得到两个元组
    # stack：把列表中的多个张量堆叠成一个张量
    texts = torch.stack(texts)    # (batch_size, seq_len) 将多个1维张量沿新维度堆叠成2维
    labels = torch.stack(labels)  # (batch_size,) 将多个0维张量堆叠成1维
    return texts, labels  # 返回批量的文本和标签张量


# ======================== 数据加载主函数 ========================

def load_data(config):
    """
    加载并划分数据集，构建词汇表和DataLoader

    这是数据预处理的"总指挥"函数，按顺序完成以下步骤：
    1. 处理原始数据（标签0/4 → 0/1）
    2. 读取处理后的数据
    3. 如果数据太多，采样一个子集（CPU模式下加速）
    4. 划分训练集/验证集/测试集
    5. 构建词汇表
    6. 加载GloVe词向量
    7. 创建DataLoader

    Args:
        config: 配置字典（包含文件路径、超参数等）

    Returns:
        train_loader: 训练集数据加载器
        val_loader: 验证集数据加载器
        test_loader: 测试集数据加载器
        word2idx: 单词→索引映射
        idx2word: 索引→单词映射
        embedding_matrix: GloVe词嵌入矩阵
    """
    # 步骤1：准备训练数据（如果已处理过则跳过）
    prepare_train_data(config['raw_data_path'], config['train_data_path'])  # 传入原始路径和保存路径

    # 步骤2：读取处理后的CSV文件
    print("正在读取训练数据...")
    df = pd.read_csv(config['train_data_path'], header=None)  # 读取CSV为DataFrame，无表头
    # header=None：没有表头，第一行就是数据

    # 第5列是推文文本内容，第7列是标签（0或1）
    # astype(str)：确保文本列被当作字符串处理（防止有些行被pandas自动推断为数字类型）
    # .tolist()：把pandas的Series转成Python列表
    texts = df[5].astype(str).tolist()  # 取第5列文本，转为字符串列表
    labels = df[7].astype(int).tolist()  # 取第7列标签，转为整数列表

    # 步骤3：CPU模式下取子集加速训练
    # 160万条数据在CPU上训练太慢，采样20万条来演示
    if config.get('max_samples') and len(texts) > config['max_samples']:  # config.get()安全取值，key不存在返回None
        print(f"数据量过大({len(texts)}条)，采样{config['max_samples']}条用于训练")  # 提示采样操作
        from sklearn.model_selection import train_test_split  # 延迟导入，仅在需要时才导入sklearn
        # train_test_split：随机划分数据
        # train_size=200000：只取20万条
        # stratify=labels：保证正负样本比例和原始数据一致（分层采样）
        # random_state=42：固定随机种子，保证每次运行结果一样（42是惯例值）
        texts, _, labels, _ = train_test_split(  # _ 表示丢弃不需要的数据
            texts, labels, train_size=config['max_samples'],
            random_state=42, stratify=labels
        )

    # 步骤4：划分训练/验证/测试集 (80%/10%/10%)
    from sklearn.model_selection import train_test_split  # 导入数据划分工具

    # 第一次划分：80%训练，20%临时
    # stratify=labels保证划分后正负样本比例与原数据一致
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels  # test_size=0.2即20%做临时集
    )
    # 第二次划分：临时集中的50%给验证，50%给测试
    # 相当于原始数据的10%验证、10%测试
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels  # 0.5×20%=10%
    )

    print(f"数据划分完成: 训练集{len(train_texts)}, 验证集{len(val_texts)}, 测试集{len(test_texts)}")  # 打印各集合大小

    # 步骤5：构建词汇表（只用训练集，避免信息泄漏）
    # 注意：词汇表只能用训练集来建，不能用验证集和测试集
    # 否则模型就"偷看"了测试数据，评估结果就不准确了（这叫数据泄漏）
    word2idx, idx2word = build_vocab(train_texts, max_size=config['vocab_size'])  # 只用训练集文本构建词汇表
    print(f"词汇表大小: {len(word2idx)}")  # 打印实际词汇表大小

    # 步骤6：加载GloVe词向量
    embedding_matrix = load_glove_embeddings(
        config['glove_path'], word2idx, config['embedding_dim']  # 传入GloVe路径、词汇表和嵌入维度
    )

    # 步骤7：创建数据集对象和数据加载器
    # 数据集对象：负责把原始文本→数字序列
    train_dataset = SentimentDataset(train_texts, train_labels, word2idx, config['max_seq_len'])  # 训练集数据集
    val_dataset = SentimentDataset(val_texts, val_labels, word2idx, config['max_seq_len'])  # 验证集数据集
    test_dataset = SentimentDataset(test_texts, test_labels, word2idx, config['max_seq_len'])  # 测试集数据集

    # DataLoader：负责一个batch一个batch地取数据
    # shuffle=True：训练集打乱顺序（防止模型记住数据的排列顺序）
    # shuffle=False：验证集和测试集不打乱（评估结果需要可重复）
    # collate_fn=collate_fn：使用自定义的批处理函数
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)  # 训练集加载器
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)  # 验证集加载器
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn)  # 测试集加载器

    return train_loader, val_loader, test_loader, word2idx, idx2word, embedding_matrix  # 返回所有加载器和辅助数据


# ==============================================================================
# 第二部分：模型定义
# ==============================================================================
# 【这一部分在做什么？】
# 定义两个模型：
#   1. OriginalLSTM —— 原始模型（和项目原有代码结构一样，作为对比基准）
#   2. ImprovedLSTM —— 改良模型（加入双向LSTM、Dropout、GloVe等优化）
# ==============================================================================


class OriginalLSTM(nn.Module):
    """
    原始LSTM模型 —— 与项目原有代码结构完全一致

    【网络结构图】
    输入序列 → Embedding(随机初始化) → LSTM(1层, 单向, hidden=100) → Linear(100→2) → 输出

    【这个模型有什么问题？】
    1. 词向量随机初始化 → 模型要花大量时间从头学"词义"
    2. 单层单向LSTM → 只能看到前面的词，看不到后面的词
    3. 没有Dropout → 容易过拟合（训练集表现好，测试集表现差）
    4. 只用最后一步的隐藏状态 → 丢失了序列中间位置的重要信息
    5. 分类器只有一个Linear层 → 表达能力有限
    """

    def __init__(self, hidden_size, embedding_dim, vocab_size):
        """
        构造函数：定义模型的各层

        Args:
            hidden_size: LSTM隐藏层维度（100）
            embedding_dim: 词嵌入维度（300）
            vocab_size: 词汇表大小（20000+2）
        """
        # 调用父类nn.Module的构造方法（必须的，否则PyTorch的机制无法正常工作）
        super(OriginalLSTM, self).__init__()  # super()调用父类__init__，注册模型的参数管理机制

        # 【第1层：词嵌入层】
        # 把每个单词的索引号转成一个300维的向量
        # 输入：(seq_len, batch_size)的整数索引
        # 输出：(seq_len, batch_size, 300)的浮点向量
        self.embedding = nn.Embedding(vocab_size, embedding_dim)  # 创建嵌入层，参数量为vocab_size×embedding_dim

        # 【第2层：LSTM层】
        # 输入：300维的词向量序列
        # 输出：100维的隐藏状态序列
        # num_layers=1：只堆叠1层LSTM
        # 没有bidirectional=True：只从左到右读，不从右到左读
        # LSTM门控机制：通过遗忘门、输入门、输出门三个门控来控制信息的流动
        #   遗忘门：决定从细胞状态中丢弃哪些信息（sigmoid→0~1的权重）
        #   输入门：决定哪些新信息写入细胞状态
        #   输出门：决定从细胞状态中输出哪些信息作为隐藏状态
        self.encoder = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size, num_layers=1)  # 单层单向LSTM

        # 【第3层：全连接分类层】
        # 把100维的隐藏状态映射到2维输出（正面/负面）
        self.predictor = nn.Linear(hidden_size, 2)  # 线性变换：y = xW^T + b，输出2维分类logits

    def forward(self, seq):
        """
        前向传播：数据从输入到输出的完整计算流程

        数据流向：
        seq(索引序列) → embedding(词向量) → lstm(隐藏状态) → linear(分类结果)

        Args:
            seq: 输入序列索引，形状为(seq_len, batch_size)
                 seq_len=这条推文有多少个单词
                 batch_size=这个batch有多少条推文

        Returns:
            preds: 分类预测值，形状为(batch_size, 2)
                   每行2个数分别代表"负面"和"正面"的得分
        """
        # 第1步：词嵌入 —— 把整数索引变成300维向量
        # nn.Embedding内部维护一个(vocab_size, 300)的查找表
        # 输入索引i时，直接查表返回第i行向量，相当于one-hot后再矩阵乘法
        embedded = self.embedding(seq)  # (seq_len, batch, 300) 查表得到每个词的嵌入向量

        # 第2步：LSTM编码 —— 把词向量序列变成隐藏状态
        # LSTM核心原理：通过门控机制解决RNN的长期依赖问题
        #   细胞状态C像传送带，信息可以在上面几乎不变地流动（加法而非乘法）
        # output: (seq_len, batch, 100) —— 每个时间步的输出（即每个词的编码）
        # hidden: (1, batch, 100) —— 最后一个时间步的隐藏状态h
        # cell: (1, batch, 100) —— 最后一个时间步的细胞状态C
        output, (hidden, cell) = self.encoder(embedded)  # LSTM前向计算，返回输出和最终状态

        # 第3步：分类预测
        # hidden.squeeze(0)：去掉第0维(大小为1的维度)
        # 从(1, batch, 100)变成(batch, 100)
        # 然后通过Linear层，从100维映射到2维
        preds = self.predictor(hidden.squeeze(0))  # (batch, 2) 用最后时刻隐藏状态做分类

        return preds  # 返回分类logits，未经过softmax


class ImprovedLSTM(nn.Module):
    """
    改良版LSTM模型（BiLSTM）

    【网络结构图】
    输入序列
      → Embedding(GloVe预训练, 300d)
      → Dropout(0.5)            ← 新增：防过拟合
      → BiLSTM(2层, 双向, hidden=128) ← 改良：2层+双向
      → Max Pooling              ← 新增：聚合全局信息
      → Dropout(0.5)            ← 新增：防过拟合
      → FC(256→128) → ReLU → Dropout(0.5) → FC(128→2) ← 新增：深层分类器
      → 输出

    【改良要点】
    1. 双向LSTM (BiLSTM)：同时从前到后和从后到前读文本，捕获双向语义
       例如"I don't like it"——单向LSTM读到"don't"时还不知道后面是"like"
    2. 多层LSTM (2层)：第1层学基础特征，第2层学更抽象的特征
    3. Dropout正则化：训练时随机丢弃50%的神经元，防止过拟合
    4. GloVe预训练词向量：从已有的语义知识开始，不用从零学
    5. 最大池化聚合：取整个序列中每个维度的最大值，捕获最重要的信息
    6. 深层分类器：2个全连接层+ReLU，比单个Linear层表达力更强
    """

    def __init__(self, hidden_size, embedding_dim, vocab_size,
                 num_layers=2, dropout=0.5, bidirectional=True,
                 embedding_matrix=None, freeze_embeddings=False):
        """
        构造函数：定义改良模型的各层

        Args:
            hidden_size: LSTM隐藏层维度（128，比原始的100更大）
            embedding_dim: 词嵌入维度（300）
            vocab_size: 词汇表大小
            num_layers: LSTM层数（2层，原始是1层）
            dropout: Dropout概率（0.5 = 50%概率丢弃）
            bidirectional: 是否双向（True = 前向+后向）
            embedding_matrix: GloVe预训练词嵌入矩阵（原始模型没有这个）
            freeze_embeddings: 是否冻结词嵌入层（True=不更新词向量，False=微调）
        """
        super(ImprovedLSTM, self).__init__()  # 调用父类构造函数，初始化PyTorch模块机制

        # 保存关键参数，后面的forward方法会用到
        self.hidden_size = hidden_size  # 保存隐藏层维度，分类器构建时需要
        self.num_layers = num_layers  # 保存LSTM层数
        self.bidirectional = bidirectional  # 保存是否双向的标志
        # 方向数：双向=2（前向+后向），单向=1
        # 双向LSTM将前向和后向的隐藏状态拼接，所以输出维度是hidden_size×方向数
        self.num_directions = 2 if bidirectional else 1  # 条件表达式确定方向数

        # 【第1层：词嵌入层】—— 和原始模型的关键区别：加载GloVe预训练向量
        self.embedding = nn.Embedding(vocab_size, embedding_dim)  # 先创建默认随机初始化的嵌入层
        if embedding_matrix is not None:  # 如果提供了预训练矩阵
            # 把GloVe矩阵赋值给Embedding层的权重
            # nn.Parameter：告诉PyTorch这是一个"可学习的参数"
            # 这样在训练时它会被优化器更新，也会被保存到模型文件中
            self.embedding.weight = nn.Parameter(
                torch.FloatTensor(embedding_matrix)  # 将NumPy数组转为PyTorch的FloatTensor
            )
            if freeze_embeddings:  # 如果选择冻结词向量
                # 冻结词向量：不让梯度更新它（保留GloVe的语义知识）
                # 本实验设为False，允许微调
                # requires_grad=False表示反向传播时不计算该参数的梯度
                self.embedding.weight.requires_grad = False  # 禁止梯度更新，参数在训练中保持不变

        # 【第2层：嵌入后Dropout】—— 原始模型没有
        # Dropout正则化原理：训练时以概率p随机将神经元输出置为0
        # 这迫使网络不能过度依赖某个特定神经元，从而提高泛化能力
        # 推理时Dropout不生效，所有神经元都参与计算，输出会乘以(1-p)补偿
        self.embed_dropout = nn.Dropout(dropout)  # 创建Dropout层，p=0.5表示50%概率丢弃

        # 【第3层：多层双向LSTM】—— 核心改良
        # input_size=300：输入是300维词向量
        # hidden_size=128：隐藏状态是128维
        # num_layers=2：堆叠2层LSTM
        #   第1层LSTM的输出作为第2层LSTM的输入
        #   第2层能在第1层提取的特征基础上学习更高级的抽象特征
        # dropout=0.5：层间Dropout（只在num_layers>1时生效）
        #   注意：这是LSTM层与层之间的Dropout，不是时间步之间的
        # bidirectional=True：同时从前到后和从后到前处理序列
        #   前向LSTM：从第1个词读到第n个词，捕捉上文信息
        #   后向LSTM：从第n个词读到第1个词，捕捉下文信息
        #   输出：前向和后向隐藏状态拼接，维度翻倍
        # batch_first=False：输入格式是(seq_len, batch, features)
        self.encoder = nn.LSTM(
            input_size=embedding_dim,  # 输入特征维度=词嵌入维度300
            hidden_size=hidden_size,  # 隐藏状态维度=128
            num_layers=num_layers,  # LSTM堆叠层数=2
            dropout=dropout if num_layers > 1 else 0,  # 只有2层以上才启用层间Dropout，否则设为0
            bidirectional=bidirectional,  # 启用双向LSTM
            batch_first=False  # 输入形状为(seq_len, batch, features)而非(batch, seq_len, features)
        )

        # 【第4层：LSTM输出后Dropout】—— 原始模型没有
        self.lstm_dropout = nn.Dropout(dropout)  # 对LSTM输出再做一次Dropout，双重正则化

        # 【第5层：深层分类器】—— 原始模型只有一个Linear层
        # 输入维度 = hidden_size × 方向数
        # 双向LSTM：128 × 2 = 256维（前向128维 + 后向128维拼接）
        # 单向LSTM：128 × 1 = 128维
        classifier_input_size = hidden_size * self.num_directions  # 计算分类器实际输入维度

        # nn.Sequential：把多个层串在一起，数据会依次流过每一层
        # Linear(256→128)：降维，从256维映射到128维，减少参数量
        # ReLU：激活函数，引入非线性（让模型能学到复杂模式）
        #   ReLU(x) = max(0, x)，将负值截断为0，保留正值不变
        #   没有激活函数的话，多层线性变换等价于一层，失去深层意义
        # Dropout(0.5)：再防一次过拟合，分类器中每层都加Dropout是常见做法
        # Linear(128→2)：最终输出2维（正面/负面的原始得分，即logits）
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_size, hidden_size),  # 第一层全连接：256→128
            nn.ReLU(),  # ReLU激活函数，增加非线性表达能力
            nn.Dropout(dropout),  # 分类器中的Dropout，防止分类器过拟合
            nn.Linear(hidden_size, 2)  # 第二层全连接：128→2，输出二分类logits
        )

    def forward(self, seq):
        """
        前向传播：改良版的数据计算流程

        数据流向：
        seq → Embedding → Dropout → BiLSTM → MaxPool → Dropout → FC层 → 输出

        Args:
            seq: 输入序列索引，形状为(seq_len, batch_size)

        Returns:
            logits: 分类预测值，形状为(batch_size, 2)
        """
        # 第1步：词嵌入 + Dropout
        # 先把索引变成向量，再随机丢弃一些维度
        # Dropout只影响训练阶段，推理时自动关闭
        embedded = self.embed_dropout(self.embedding(seq))  # 依次经过嵌入层和Dropout层
        # embedded: (seq_len, batch, 300)

        # 第2步：BiLSTM编码
        # 双向LSTM同时从左到右和从右到左处理序列
        # 前向LSTM在时刻t的隐藏状态：h_t^forward = LSTM(x_t, h_{t-1}^forward)
        # 后向LSTM在时刻t的隐藏状态：h_t^backward = LSTM(x_t, h_{t+1}^backward)
        # output在双向模式下将前向和后向的隐藏状态拼接：
        #   output[t] = [h_t^forward; h_t^backward]
        # output: (seq_len, batch, num_directions × hidden_size)
        #         = (seq_len, batch, 256)  双向时128×2=256
        # hidden: (num_layers × num_directions, batch, hidden_size)
        #         = (4, batch, 128)  2层×2方向=4
        # cell:   同hidden的形状，存储细胞状态
        output, (hidden, cell) = self.encoder(embedded)  # BiLSTM前向计算

        # 第3步：最大池化聚合 —— 原始模型只用最后一个隐藏状态
        # 最大池化(Max Pooling)原理：在指定维度上取最大值
        # output.max(dim=0)：沿着序列长度维度(seq_len)取最大值
        #   对每个特征维度，从整个序列中选出最大的值
        # [0]：max()返回(最大值张量, 最大值索引张量)，我们只要最大值
        # 效果：从整个序列中挑选出每个维度上最显著的特征
        # 为什么要这样做：一条推文的关键信息不一定在最后一个词
        #   例如"I love this movie but the ending was terrible"
        #   最重要的词"terrible"在句末，但其他句子可能关键信息在中间
        # 最大池化vs只用最后隐藏状态：
        #   最后隐藏状态只看序列末尾的信息，容易丢失中间的关键词
        #   最大池化扫描整个序列，确保不遗漏任何位置的重要信号
        if self.bidirectional:  # 双向模式
            # 双向LSTM的output已经包含了前向和后向的信息
            pooled = output.max(dim=0)[0]  # (batch, num_directions × hidden_size) = (batch, 256)
        else:  # 单向模式
            pooled = output.max(dim=0)[0]  # (batch, hidden_size) = (batch, 128)

        # 第4步：Dropout + 深层分类
        pooled = self.lstm_dropout(pooled)  # 随机丢弃50%的特征，防止过拟合
        logits = self.classifier(pooled)     # 通过FC→ReLU→Dropout→FC得到2维输出logits

        return logits  # 返回分类logits，形状(batch, 2)，后续用CrossEntropyLoss处理


# ==============================================================================
# 第三部分：训练与评估
# ==============================================================================
# 【这一部分在做什么？】
# 实现训练循环的核心逻辑：
#   1. train_one_epoch：训练一个epoch（遍历一次全部训练数据）
#   2. evaluate：在验证集/测试集上评估模型性能
#   3. train_model：完整的训练流程（多个epoch + 学习率调度 + 早停）
# ==============================================================================


def count_parameters(model):
    """
    统计模型的可训练参数总量

    做了什么：遍历模型中的所有参数（权重矩阵、偏置向量等），
    数一数总共有多少个需要学习的数字。

    为什么重要：参数量反映模型的复杂度。
    参数太多 → 容易过拟合，训练慢
    参数太少 → 表达能力不够，学不好

    Args:
        model: PyTorch模型

    Returns:
        可训练参数的总数量（整数）
    """
    # p.numel()：计算这个参数张量有多少个元素（number of elements）
    # p.requires_grad：只有需要求梯度的参数才算"可训练参数"
    # 例如：一个(256, 128)的权重矩阵有256×128=32768个参数
    return sum(p.numel() for p in model.parameters() if p.requires_grad)  # 生成器表达式求和


def train_one_epoch(model, train_loader, optimizer, criterion, device, clip_grad=1.0):
    """
    训练一个epoch

    【什么是epoch？】
    把整个训练集完整过一遍就叫一个epoch。
    一个epoch包含很多个batch（每128条数据为一个batch）。

    每个batch的训练步骤：
    1. 前向传播：把数据喂给模型，得到预测结果
    2. 计算损失：比较预测结果和真实标签的差距
    3. 反向传播：计算每个参数应该怎么调整才能减小损失
    4. 梯度裁剪：限制梯度大小，防止梯度爆炸
    5. 更新参数：用梯度调整模型参数

    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        optimizer: 优化器（如Adam，决定参数怎么更新）
        criterion: 损失函数（如CrossEntropyLoss，衡量预测和真实的差距）
        device: 计算设备（CPU或GPU）
        clip_grad: 梯度裁剪阈值（默认1.0）

    Returns:
        本epoch的平均训练损失
    """
    # 切换到训练模式
    # model.train()会启用Dropout和BatchNorm的训练行为
    # （Dropout在训练时随机丢弃，在评估时不丢弃）
    model.train()  # 设置模型为训练模式，影响Dropout/BatchNorm等层的行为

    total_loss = 0.0    # 累计总损失，初始化为0
    total_samples = 0   # 累计总样本数，初始化为0

    # 遍历训练集中的每个batch
    for batch_text, batch_label in train_loader:  # DataLoader自动迭代返回(文本张量, 标签张量)
        # 把数据搬到计算设备上（GPU或CPU）
        # .to(device)：将张量移动到指定设备，GPU上才能用GPU加速计算
        batch_text = batch_text.to(device)  # 文本张量搬到GPU/CPU
        batch_label = batch_label.to(device)  # 标签张量搬到GPU/CPU

        # 转置：从(batch, seq_len)变成(seq_len, batch)
        # 因为PyTorch的LSTM默认输入格式是(序列长度, 批大小, 特征维度)
        # .t()是矩阵转置操作，2维张量的行列互换
        batch_text = batch_text.t()  # 转置为LSTM期望的输入格式

        # 步骤1：清零梯度
        # PyTorch默认会累加梯度（grad += new_grad），所以每个batch开始前要清零
        # 如果不清零，当前batch的梯度会叠加到上一个batch的梯度上，导致更新方向错误
        optimizer.zero_grad()  # 将所有参数的梯度缓冲区清零

        # 步骤2：前向传播 —— 把数据喂给模型，得到预测结果
        # 模型的forward()方法被自动调用，数据依次流过各层
        outputs = model(batch_text)  # (batch, 2) 每条推文的2维预测logits

        # 步骤3：计算损失 —— 比较预测和真实标签的差距
        # CrossEntropyLoss内部做了softmax + 取对数 + 计算交叉熵
        # 交叉熵 = -Σ(真实概率 × log(预测概率))
        # 所以outputs直接用就行，不需要手动做softmax
        loss = criterion(outputs, batch_label)  # 计算交叉熵损失，返回标量张量

        # 步骤4：反向传播 —— 计算每个参数的梯度（该往哪个方向调整）
        # 反向传播利用链式法则，从损失函数开始逐层反向计算梯度
        # 梯度=损失对参数的偏导数，指示参数应该增大还是减小
        loss.backward()  # 自动微分计算所有requires_grad=True参数的梯度

        # 步骤5：梯度裁剪 —— 防止LSTM梯度爆炸
        # 梯度爆炸：当梯度值非常大时，参数更新幅度过大，模型不稳定
        # LSTM虽然有门控机制缓解梯度消失，但仍可能出现梯度爆炸
        # clip_grad_norm_原理：计算所有参数梯度的L2范数，如果超过阈值则等比例缩放
        #   if ||grad|| > clip_grad: grad = grad * (clip_grad / ||grad||)
        # 这样限制了梯度的最大幅度，保证训练稳定性
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)  # 全局梯度范数裁剪，阈值为1.0

        # 步骤6：更新参数 —— 根据梯度调整模型的权重
        # Adam优化器更新规则：
        #   m = β1*m + (1-β1)*grad  (一阶矩估计，梯度的指数移动平均)
        #   v = β2*v + (1-β2)*grad²  (二阶矩估计，梯度平方的指数移动平均)
        #   θ = θ - lr * m_hat / (sqrt(v_hat) + ε)  (自适应学习率更新)
        optimizer.step()  # 根据梯度更新模型参数

        # 累计损失（loss.item()是平均损失，乘以样本数得到总损失）
        total_loss += loss.item() * batch_label.size(0)  # loss.item()将张量转为Python浮点数，size(0)获取batch大小
        total_samples += batch_label.size(0)  # 累加本batch的样本数

    # 返回平均损失 = 总损失 / 总样本数
    return total_loss / total_samples  # 计算整个epoch的平均损失


def evaluate(model, data_loader, criterion, device):
    """
    在给定数据集上评估模型

    和train_one_epoch的区别：
    - 不需要反向传播和更新参数（只评估不学习）
    - 不需要Dropout（用全部神经元做预测）
    - 不需要梯度计算（节省内存和时间）

    Args:
        model: 要评估的模型
        data_loader: 数据加载器（验证集或测试集）
        criterion: 损失函数
        device: 计算设备

    Returns:
        avg_loss: 平均损失
        accuracy: 准确率（0~1之间）
    """
    # 切换到评估模式
    # model.eval()会关闭Dropout（使用全部神经元）和BatchNorm的训练行为
    # Dropout关闭：所有神经元都参与计算，输出不随机丢弃
    model.eval()  # 设置模型为评估模式

    total_loss = 0.0     # 累计总损失
    total_correct = 0    # 累计正确预测数
    total_samples = 0    # 累计总样本数

    # torch.no_grad()：告诉PyTorch不要计算梯度
    # 评估时不需要梯度，关闭后可以节省大量内存和计算
    # 原理：不构建计算图，不保存中间激活值，不分配梯度缓冲区
    with torch.no_grad():  # 上下文管理器，内部操作不记录梯度
        for batch_text, batch_label in data_loader:  # 遍历评估集的每个batch
            # 数据搬到设备上
            batch_text = batch_text.to(device)  # 文本搬到GPU/CPU
            batch_label = batch_label.to(device)  # 标签搬到GPU/CPU

            # 转置为(seq_len, batch)格式，与训练时一致
            batch_text = batch_text.t()  # 矩阵转置

            # 前向传播（只做预测，不计算梯度）
            outputs = model(batch_text)  # 获取模型预测logits

            # 计算损失
            loss = criterion(outputs, batch_label)  # 交叉熵损失

            # 累计损失
            total_loss += loss.item() * batch_label.size(0)  # 乘以batch大小还原总损失

            # 计算准确率
            # outputs.argmax(dim=1)：取每行最大值的索引（0或1），就是预测的类别
            # dim=1表示沿第1维（类别维）取最大值索引
            preds = outputs.argmax(dim=1)  # (batch,) 每个样本的预测类别
            # (preds == batch_label)：逐元素比较，相等为True(1)，不等为False(0)
            # .sum().item()：统计True的个数并转为Python整数
            total_correct += (preds == batch_label).sum().item()  # 累加正确预测数
            total_samples += batch_label.size(0)  # 累加样本数

    # 平均损失 = 总损失 / 总样本数
    avg_loss = total_loss / total_samples  # 计算平均损失
    # 准确率 = 正确数 / 总数
    accuracy = total_correct / total_samples  # 计算准确率（0~1之间的浮点数）
    return avg_loss, accuracy  # 返回平均损失和准确率


def train_model(model, train_loader, val_loader, test_loader, config, model_name="model"):
    """
    完整的训练流程（包含学习率调度和早停机制）

    训练流程：
    for 每个epoch:
        1. 在训练集上训练一个epoch
        2. 在验证集上评估
        3. 在测试集上评估
        4. 根据验证损失调整学习率
        5. 检查是否需要早停
    训练结束后加载最佳模型

    【什么是学习率调度？】
    训练初期用较大的学习率快速逼近最优解，
    训练后期用较小的学习率精细调整，避免在最优点附近来回震荡。
    本程序使用ReduceLROnPlateau：验证损失连续2个epoch不下降时，学习率减半。

    【什么是早停？】
    如果验证损失连续5个epoch都没有改善，说明模型开始过拟合了，
    就提前停止训练，用验证损失最小时的模型作为最终模型。
    早停的本质：在模型"记住"训练数据之前停止训练，保留最好的泛化能力。

    Args:
        model: 要训练的模型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        test_loader: 测试数据加载器
        config: 配置字典
        model_name: 模型名称（用于保存文件和日志）

    Returns:
        history: 训练历史记录字典，包含每epoch的损失、准确率等
    """
    # 把模型搬到计算设备上
    # 模型参数和数据必须在同一设备上才能计算
    model = model.to(DEVICE)  # 将模型所有参数和缓冲区移到GPU/CPU

    # 打印模型参数量
    param_count = count_parameters(model)  # 统计可训练参数总数
    print(f"\n{'='*60}")  # 打印分隔线
    print(f"模型: {model_name}")  # 打印模型名称
    print(f"可训练参数量: {param_count:,}")  # :, 表示千位分隔符，如1,234,567
    print(f"{'='*60}")  # 打印分隔线

    # 【优化器】Adam —— 最常用的优化算法
    # Adam = Adaptive Moment Estimation（自适应矩估计）
    # 优点：自适应学习率、收敛快、对超参数不敏感
    # lr=0.001：学习率，控制参数更新的步长
    # model.parameters()：返回模型所有可训练参数的迭代器
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])  # 创建Adam优化器

    # 【损失函数】交叉熵损失 —— 多分类任务的标准损失函数
    # 内部会自动做softmax + 取对数 + 计算交叉熵
    # softmax将logits转为概率分布，交叉熵衡量预测概率与真实标签的差异
    criterion = nn.CrossEntropyLoss()  # 创建交叉熵损失函数对象

    # 【学习率调度器】ReduceLROnPlateau
    # 原理：监控某个指标，当指标不再改善时降低学习率
    # mode='min'：监控的指标越小越好（我们监控验证损失）
    # factor=0.5：触发时学习率乘以0.5（减半）
    # patience=2：容忍2个epoch不改善后才降低学习率
    # 这种策略比固定衰减更灵活，能根据训练状态自动调整
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2  # 监控最小值，衰减因子0.5，容忍2轮
    )

    # 【早停机制】
    best_val_loss = float('inf')  # 历史最佳验证损失（初始为无穷大，任何实际损失都会更小）
    patience_counter = 0          # 连续未改善的epoch计数器，初始为0
    early_stop_patience = 5       # 容忍5个epoch不改善，超过则触发早停

    # 训练历史记录字典：保存每epoch的各项指标，方便后面画图
    history = {
        'train_loss': [],      # 训练损失列表，每个元素是一个epoch的平均损失
        'val_loss': [],        # 验证损失列表
        'val_accuracy': [],    # 验证准确率列表
        'test_loss': [],       # 测试损失列表
        'test_accuracy': [],   # 测试准确率列表
        'epoch_time': [],      # 每epoch耗时列表（秒）
        'learning_rates': [],  # 学习率变化列表，记录调度器的效果
    }

    # 保存最佳模型的参数（权重）
    # state_dict()返回模型所有参数的字典，包含权重的深拷贝
    best_model_state = None  # 初始为None，第一次验证损失下降时保存

    # ==================== 主训练循环 ====================
    for epoch in range(1, config['epochs'] + 1):  # 从1开始编号，到epochs结束
        epoch_start = time.time()  # 记录epoch开始时间，用于计算耗时

        # 1. 训练一个epoch
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)  # 返回平均训练损失

        # 2. 在验证集上评估
        val_loss, val_acc = evaluate(model, val_loader, criterion, DEVICE)  # 返回验证损失和准确率

        # 3. 在测试集上评估
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)  # 返回测试损失和准确率

        # 4. 学习率调度：根据验证损失调整学习率
        # scheduler.step(val_loss)：传入当前验证损失，调度器内部判断是否需要降低学习率
        # 如果连续patience(2)个epoch验证损失没改善，学习率乘以factor(0.5)
        scheduler.step(val_loss)  # 更新学习率
        # 获取当前学习率
        # optimizer.param_groups[0]是第一个参数组（默认所有参数在同一组）
        # ['lr']是当前参数组的学习率
        current_lr = optimizer.param_groups[0]['lr']  # 从优化器中读取当前学习率

        # 计算本epoch耗时
        epoch_time = time.time() - epoch_start  # 当前时间减去开始时间，得到耗时秒数

        # 5. 记录本epoch的各项指标到history字典
        history['train_loss'].append(train_loss)  # 记录训练损失
        history['val_loss'].append(val_loss)  # 记录验证损失
        history['val_accuracy'].append(val_acc)  # 记录验证准确率
        history['test_loss'].append(test_loss)  # 记录测试损失
        history['test_accuracy'].append(test_acc)  # 记录测试准确率
        history['epoch_time'].append(epoch_time)  # 记录本epoch耗时
        history['learning_rates'].append(current_lr)  # 记录当前学习率

        # 打印本epoch的训练日志
        # :2d表示2位整数，:.4f表示4位小数，:.2f表示2位小数
        print(f"Epoch {epoch:2d}/{config['epochs']} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}% | "
              f"LR: {current_lr:.6f} | Time: {epoch_time:.1f}s")

        # 6. 早停判断
        if val_loss < best_val_loss:  # 当前验证损失是否比历史最佳更低
            # 验证损失改善了！保存当前模型为最佳模型
            best_val_loss = val_loss  # 更新最佳验证损失
            patience_counter = 0  # 重置计数器，因为有了新的改善
            best_model_state = model.state_dict().copy()  # 深拷贝当前模型的所有参数
            # 把最佳模型保存到文件（.pt是PyTorch模型的常见扩展名）
            # state_dict()返回有序字典，包含所有可学习参数
            torch.save(model.state_dict(),
                       os.path.join(config['output_dir'], f'{model_name}_best.pt'))  # 保存到results目录
        else:
            # 验证损失没改善，计数器+1
            patience_counter += 1  # 未改善计数器加1
            if patience_counter >= early_stop_patience:  # 是否超过容忍次数
                # 连续5个epoch都没改善，触发早停
                print(f"早停触发！验证损失在{early_stop_patience}个epoch内未改善")  # 提示早停原因
                break  # 跳出训练循环，不再继续训练

    # ==================== 训练结束 ====================

    # 加载最佳模型的参数（不使用最后一个epoch的模型，用验证损失最小的那个）
    # 最后一个epoch的模型可能已经过拟合，不如验证损失最小时的好
    if best_model_state is not None:  # 确保有保存过最佳模型
        model.load_state_dict(best_model_state)  # 将保存的参数重新加载到模型中

    # 用最佳模型在测试集上做最终评估
    final_test_loss, final_test_acc = evaluate(model, test_loader, criterion, DEVICE)  # 获取最终测试结果
    print(f"\n{model_name} 最终测试结果: Loss={final_test_loss:.4f}, Accuracy={final_test_acc*100:.2f}%")  # 打印最终结果

    # 把最终结果也保存到history里
    history['final_test_loss'] = final_test_loss  # 最终测试损失
    history['final_test_acc'] = final_test_acc  # 最终测试准确率
    history['param_count'] = param_count  # 参数量
    history['best_val_loss'] = best_val_loss  # 最佳验证损失

    # 把训练历史保存为JSON文件（方便后续分析和画图）
    # json.dump：将Python对象序列化为JSON格式写入文件
    # indent=2：缩进2个空格，使JSON文件更易读
    with open(os.path.join(config['output_dir'], f'{model_name}_history.json'), 'w') as f:  # 打开文件用于写入
        json.dump(history, f, indent=2)  # 将history字典写入JSON文件

    return history  # 返回训练历史字典


# ==============================================================================
# 第四部分：可视化与对比分析
# ==============================================================================
# 【这一部分在做什么？】
# 把训练过程中的数据画成图表，直观地展示新旧模型的差异。
# 包括：训练曲线对比图、学习率变化图、模型结构示意图。
# ==============================================================================


def plot_training_curves(orig_history, improved_history, output_dir):
    """
    绘制训练曲线对比图（2×2子图）

    包含4张小图：
    - 左上：训练损失对比
    - 右上：验证损失对比
    - 左下：测试准确率对比
    - 右下：验证准确率对比

    Args:
        orig_history: 原始模型的训练历史
        improved_history: 改良模型的训练历史
        output_dir: 图片保存目录
    """
    # 生成x轴的epoch编号
    # range(1, n+1)生成从1开始的连续整数，与epoch编号对应
    epochs_orig = range(1, len(orig_history['train_loss']) + 1)  # 原始模型的epoch编号
    epochs_improved = range(1, len(improved_history['train_loss']) + 1)  # 改良模型的epoch编号（可能因早停而不同）

    # 创建2×2的子图画布，整个图的大小为14×10英寸
    # fig是整个画布，axes是2×2的子图数组
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))  # 2行2列子图

    # --- 左上子图：训练损失对比 ---
    # 'b-o'：蓝色(b)实线(-)圆形标记(o)；'r-s'：红色(r)实线(-)方形标记(s)
    # markersize=4：标记大小为4点
    axes[0, 0].plot(epochs_orig, orig_history['train_loss'], 'b-o', label='Original LSTM', markersize=4)  # 绘制原始模型曲线
    axes[0, 0].plot(epochs_improved, improved_history['train_loss'], 'r-s', label='Improved LSTM', markersize=4)  # 绘制改良模型曲线
    axes[0, 0].set_xlabel('Epoch')     # x轴标签
    axes[0, 0].set_ylabel('Loss')      # y轴标签
    axes[0, 0].set_title('Training Loss Comparison')  # 子图标题
    axes[0, 0].legend()                # 显示图例
    axes[0, 0].grid(True, alpha=0.3)   # 显示网格（透明度0.3，alpha控制透明度）

    # --- 右上子图：验证损失对比 ---
    axes[0, 1].plot(epochs_orig, orig_history['val_loss'], 'b-o', label='Original LSTM', markersize=4)
    axes[0, 1].plot(epochs_improved, improved_history['val_loss'], 'r-s', label='Improved LSTM', markersize=4)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Validation Loss Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # --- 左下子图：测试准确率对比 ---
    # 注意：准确率要乘以100转为百分比
    # 列表推导式：[a*100 for a in ...] 将每个准确率值转为百分比
    axes[1, 0].plot(epochs_orig, [a*100 for a in orig_history['test_accuracy']], 'b-o', label='Original LSTM', markersize=4)
    axes[1, 0].plot(epochs_improved, [a*100 for a in improved_history['test_accuracy']], 'r-s', label='Improved LSTM', markersize=4)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_title('Test Accuracy Comparison')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # --- 右下子图：验证准确率对比 ---
    axes[1, 1].plot(epochs_orig, [a*100 for a in orig_history['val_accuracy']], 'b-o', label='Original LSTM', markersize=4)
    axes[1, 1].plot(epochs_improved, [a*100 for a in improved_history['val_accuracy']], 'r-s', label='Improved LSTM', markersize=4)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].set_title('Validation Accuracy Comparison')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # 自动调整子图间距，防止标签重叠
    plt.tight_layout()  # tight_layout自动计算子图间距
    # 保存图片（dpi=150：分辨率150像素/英寸，文件大小和质量适中）
    plt.savefig(os.path.join(output_dir, 'training_curves_comparison.png'), dpi=150)  # 保存为PNG文件
    plt.close()  # 关闭图片，释放内存；不关闭会导致图形对象累积占用内存
    print(f"训练曲线对比图已保存: {output_dir}/training_curves_comparison.png")  # 提示保存路径


def plot_learning_rate_comparison(orig_history, improved_history, output_dir):
    """
    绘制学习率变化对比图

    为什么要画这个图：展示学习率调度器的效果。
    可以看到学习率在什么时候降低了（验证损失不改善时）。

    Args:
        orig_history: 原始模型的训练历史
        improved_history: 改良模型的训练历史
        output_dir: 图片保存目录
    """
    fig, ax = plt.subplots(figsize=(10, 5))  # 创建单个子图，大小10×5英寸

    epochs_orig = range(1, len(orig_history['learning_rates']) + 1)  # 原始模型的epoch编号
    epochs_improved = range(1, len(improved_history['learning_rates']) + 1)  # 改良模型的epoch编号

    # 绘制两个模型的学习率变化曲线
    ax.plot(epochs_orig, orig_history['learning_rates'], 'b-o', label='Original LSTM', markersize=4)  # 原始模型学习率
    ax.plot(epochs_improved, improved_history['learning_rates'], 'r-s', label='Improved LSTM', markersize=4)  # 改良模型学习率
    ax.set_xlabel('Epoch')  # x轴标签
    ax.set_ylabel('Learning Rate')  # y轴标签
    ax.set_title('Learning Rate Schedule Comparison')  # 图标题
    ax.legend()  # 显示图例
    ax.grid(True, alpha=0.3)  # 显示半透明网格
    ax.set_yscale('log')  # y轴用对数刻度；原因：学习率变化范围大（如0.001到0.0001），对数刻度更直观

    plt.tight_layout()  # 自动调整布局
    plt.savefig(os.path.join(output_dir, 'learning_rate_comparison.png'), dpi=150)  # 保存为PNG
    plt.close()  # 关闭图形释放内存
    print(f"学习率对比图已保存: {output_dir}/learning_rate_comparison.png")  # 提示保存路径


def print_comparison_table(orig_history, improved_history):
    """
    打印新旧模型量化对比表格

    在终端输出一个整齐的表格，逐项对比两个模型的各项指标，
    让人一目了然地看到改良带来了多少提升。

    Args:
        orig_history: 原始模型的训练历史
        improved_history: 改良模型的训练历史

    Returns:
        comparison: 对比结果字典，方便保存到文件
    """
    # 打印表头
    print("\n" + "=" * 70)  # 打印70个等号作为分隔线
    print("                    模型性能量化对比表")  # 表格标题
    print("=" * 70)  # 分隔线
    # {:<25} 表示左对齐，占25个字符宽度；<表示左对齐，25表示字段宽度
    print(f"{'指标':<25} {'原始LSTM':<20} {'改良LSTM':<20} {'提升':<15}")  # 列标题
    print("-" * 70)  # 70个短横线作为表头分隔线

    # 1. 最终测试准确率
    orig_acc = orig_history['final_test_acc'] * 100   # 转为百分比（原始值0~1乘以100变为0~100）
    impr_acc = improved_history['final_test_acc'] * 100  # 改良模型准确率百分比
    acc_diff = impr_acc - orig_acc  # 提升量：改良-原始，正值表示改良更好
    print(f"{'测试准确率(%)':<25} {orig_acc:<20.2f} {impr_acc:<20.2f} {acc_diff:+.2f}%")  # :+.2f带正负号，保留2位小数

    # 2. 最终测试损失
    orig_loss = orig_history['final_test_loss']  # 原始模型测试损失
    impr_loss = improved_history['final_test_loss']  # 改良模型测试损失
    loss_diff = impr_loss - orig_loss  # 损失差值，负值表示改良更好（损失更低）
    print(f"{'测试损失':<25} {orig_loss:<20.4f} {impr_loss:<20.4f} {loss_diff:+.4f}")  # 4位小数显示损失

    # 3. 最佳验证损失
    orig_best_val = orig_history['best_val_loss']  # 原始模型最佳验证损失
    impr_best_val = improved_history['best_val_loss']  # 改良模型最佳验证损失
    print(f"{'最佳验证损失':<25} {orig_best_val:<20.4f} {impr_best_val:<20.4f} {impr_best_val-orig_best_val:+.4f}")  # 负值=改良更好

    # 4. 可训练参数量
    orig_params = orig_history['param_count']  # 原始模型参数量
    impr_params = improved_history['param_count']  # 改良模型参数量
    print(f"{'可训练参数量':<25} {orig_params:<20,} {impr_params:<20,} {impr_params-orig_params:+,}")  # :, 千位分隔符

    # 5. 训练总时间
    orig_time = sum(orig_history['epoch_time'])  # 原始模型所有epoch耗时之和
    impr_time = sum(improved_history['epoch_time'])  # 改良模型所有epoch耗时之和
    print(f"{'训练总时间(秒)':<25} {orig_time:<20.1f} {impr_time:<20.1f} {impr_time-orig_time:+.1f}")  # 1位小数

    # 6. 实际训练轮数
    orig_epochs = len(orig_history['train_loss'])  # 原始模型实际训练了多少轮（可能因早停而少于设定值）
    impr_epochs = len(improved_history['train_loss'])  # 改良模型实际训练轮数
    print(f"{'训练轮数':<25} {orig_epochs:<20} {impr_epochs:<20} {impr_epochs-orig_epochs:+d}")  # :+d带正负号的整数

    # 7. 最高验证准确率
    orig_best_val_acc = max(orig_history['val_accuracy']) * 100  # 取验证准确率列表中的最大值，转为百分比
    impr_best_val_acc = max(improved_history['val_accuracy']) * 100  # 改良模型最高验证准确率
    print(f"{'最高验证准确率(%)':<25} {orig_best_val_acc:<20.2f} {impr_best_val_acc:<20.2f} {impr_best_val_acc-orig_best_val_acc:+.2f}%")  # 百分比显示

    print("=" * 70)  # 表格底部分隔线

    # 返回对比结果字典，方便保存到JSON文件
    return {
        'orig_acc': orig_acc, 'impr_acc': impr_acc,  # 两个模型的测试准确率
        'orig_loss': orig_loss, 'impr_loss': impr_loss,  # 两个模型的测试损失
        'orig_params': orig_params, 'impr_params': impr_params,  # 两个模型的参数量
        'orig_time': orig_time, 'impr_time': impr_time,  # 两个模型的训练时间
        'orig_epochs': orig_epochs, 'impr_epochs': impr_epochs,  # 两个模型的训练轮数
    }


def plot_model_structure_comparison(output_dir):
    """
    绘制模型结构对比示意图

    用方块+箭头的方式画出两个模型的结构，直观展示差异。
    左边是原始模型（浅蓝色），右边是改良模型（浅绿色）。
    红色标注原始模型的缺陷，绿色标注改良模型的改进点。
    """
    # 创建1×2的子图画布，1行2列并排显示两个模型
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))  # 大小14×8英寸

    # ==================== 左图：原始LSTM结构 ====================
    ax = axes[0]  # 取左边的子图
    ax.set_xlim(0, 10)  # 设置x轴范围0~10
    ax.set_ylim(0, 10)  # 设置y轴范围0~10
    ax.set_title('Original LSTM', fontsize=14, fontweight='bold')  # 加粗标题

    # 定义各层的位置和文字
    # 格式：(x坐标, y坐标, 显示文字)
    layers_orig = [
        (5, 8.5, 'Embedding\n(随机初始化)'),     # 嵌入层
        (5, 6.5, 'LSTM\n(1层, 单向)'),           # LSTM层
        (5, 4.5, 'Linear\n(hidden -> 2)'),       # 分类层
    ]
    # 画方块
    for x, y, text in layers_orig:  # 遍历每层
        rect = plt.Rectangle((x-2.5, y-0.7), 5, 1.4, fill=True,  # 左下角坐标、宽度5、高度1.4
                              facecolor='lightblue', edgecolor='black', linewidth=1.5)  # 浅蓝色填充、黑色边框
        ax.add_patch(rect)  # 将矩形添加到子图
        ax.text(x, y, text, ha='center', va='center', fontsize=10)  # 居中显示文字，ha=水平对齐，va=垂直对齐

    # 画箭头（表示数据流向）
    # annotate()绘制箭头：xy=箭头终点，xytext=箭头起点
    ax.annotate('', xy=(5, 7.8), xytext=(5, 7.2),  # 从y=7.2指向y=7.8的箭头
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))  # 箭头样式：黑色实线，线宽1.5
    ax.annotate('', xy=(5, 5.8), xytext=(5, 5.2),  # LSTM到Linear的箭头
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))

    # 标注原始模型的缺陷（红色文字）
    defects = [  # 缺陷列表：(x, y, 文字, 颜色)
        (8.5, 8.5, 'x 无预训练词向量', 'red'),
        (8.5, 6.5, 'x 无Dropout正则化', 'red'),
        (8.5, 4.5, 'x 仅用最后隐藏状态', 'red'),
    ]
    for x, y, text, color in defects:  # 遍历缺陷
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color)  # 红色文字标注

    ax.axis('off')  # 隐藏坐标轴，示意图不需要坐标

    # ==================== 右图：改良LSTM结构 ====================
    ax = axes[1]  # 取右边的子图
    ax.set_xlim(0, 10)  # 设置x轴范围
    ax.set_ylim(0, 10)  # 设置y轴范围
    ax.set_title('Improved LSTM (BiLSTM)', fontsize=14, fontweight='bold')  # 加粗标题

    # 改良模型的层更多
    layers_impr = [
        (5, 9.0, 'Embedding\n(GloVe预训练+冻结)'),  # 嵌入层（GloVe预训练）
        (5, 7.5, 'Dropout(0.5)'),                    # Dropout层
        (5, 5.8, 'BiLSTM\n(2层, 双向)'),             # 双向LSTM层
        (5, 4.0, 'Max Pooling'),                     # 最大池化层
        (5, 2.5, 'Dropout(0.5)'),                    # Dropout层
        (5, 1.0, 'FC->ReLU->Dropout->FC'),           # 深层分类器
    ]
    for x, y, text in layers_impr:  # 遍历每层
        rect = plt.Rectangle((x-2.5, y-0.6), 5, 1.2, fill=True,  # 宽5，高1.2
                              facecolor='lightgreen', edgecolor='black', linewidth=1.5)  # 浅绿色填充
        ax.add_patch(rect)  # 添加矩形到子图
        ax.text(x, y, text, ha='center', va='center', fontsize=9)  # 居中文字

    # 画箭头（改良模型层更多，需要更多箭头）
    for y_from, y_to in [(8.4, 8.1), (6.9, 6.4), (5.2, 4.6), (3.4, 3.1), (1.9, 1.6)]:  # 各层之间的箭头坐标
        ax.annotate('', xy=(5, y_from), xytext=(5, y_to),  # 从y_to指向y_from
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))  # 黑色箭头

    # 标注改良点（绿色文字）
    improvements = [  # 改良点列表
        (8.8, 9.0, 'GloVe 300d', 'green'),       # GloVe词向量
        (8.8, 7.5, '防过拟合', 'green'),          # Dropout防过拟合
        (8.8, 5.8, '前后向语义', 'green'),        # 双向LSTM捕获前后向语义
        (8.8, 4.0, '全局信息', 'green'),          # 最大池化获取全局信息
        (8.8, 2.5, '防过拟合', 'green'),          # Dropout防过拟合
        (8.8, 1.0, '深层分类器', 'green'),        # 深层分类器
    ]
    for x, y, text, color in improvements:  # 遍历改良点
        ax.text(x, y, text, ha='center', va='center', fontsize=9, color=color, fontweight='bold')  # 绿色加粗文字

    ax.axis('off')  # 隐藏坐标轴

    plt.tight_layout()  # 自动调整布局
    plt.savefig(os.path.join(output_dir, 'model_structure_comparison.png'), dpi=150)  # 保存为PNG
    plt.close()  # 关闭图形释放内存
    print(f"模型结构对比图已保存: {output_dir}/model_structure_comparison.png")  # 提示保存路径


# ==============================================================================
# 第五部分：主函数
# ==============================================================================
# 【主函数在做什么？】
# 按顺序执行整个实验流程：
# 1. 加载数据 → 2. 创建原始模型 → 3. 创建改良模型
# 4. 训练原始模型 → 5. 训练改良模型 → 6. 对比分析 → 7. 画图
# ==============================================================================


def main():
    """主函数：执行完整的对比实验流程"""
    # 打印实验标题
    print("=" * 70)  # 70个等号组成的分隔线
    print("       LSTM情感分析 - 原始模型与改良模型对比实验")  # 实验名称
    print("=" * 70)  # 分隔线

    # ==================== 步骤1：加载数据 ====================
    print("\n[步骤1] 加载数据...")  # 提示当前进度
    # 调用load_data函数，完成所有数据预处理工作
    # 解包返回的6个值：3个DataLoader + 2个词汇表映射 + 1个嵌入矩阵
    train_loader, val_loader, test_loader, word2idx, idx2word, embedding_matrix = load_data(CONFIG)  # 传入全局配置
    vocab_size = len(word2idx)  # 实际词汇表大小（含<pad>和<unk>，通常是20000）
    print(f"数据加载完成! 词汇表大小: {vocab_size}")  # 确认数据加载完成

    # ==================== 步骤2：创建原始模型 ====================
    print("\n[步骤2] 创建原始LSTM模型...")  # 提示进度
    # 和项目原有代码参数一致：hidden_size=100, embedding_dim=300
    orig_model = OriginalLSTM(
        hidden_size=100,        # LSTM隐藏层100维（原始模型设定）
        embedding_dim=300,      # 词嵌入300维
        vocab_size=vocab_size   # 词汇表大小
    )

    # ==================== 步骤3：创建改良模型 ====================
    print("\n[步骤3] 创建改良LSTM模型...")  # 提示进度
    improved_model = ImprovedLSTM(
        hidden_size=128,                # 隐藏层更大：100→128，增强表达能力
        embedding_dim=300,              # 词嵌入维度不变，与GloVe一致
        vocab_size=vocab_size,          # 词汇表大小
        num_layers=2,                   # LSTM层数：1→2，多层能学习更抽象的特征
        dropout=0.5,                    # Dropout概率：0→0.5，50%概率随机丢弃防过拟合
        bidirectional=True,             # 双向：单向→双向，同时捕获前后文信息
        embedding_matrix=embedding_matrix,  # GloVe预训练向量，提供丰富的语义先验知识
        freeze_embeddings=False         # 不冻结，允许微调词向量以适应情感分析任务
    )

    # ==================== 步骤4：训练原始模型 ====================
    print("\n[步骤4] 训练原始LSTM模型...")  # 提示进度
    orig_history = train_model(
        orig_model, train_loader, val_loader, test_loader,  # 传入模型和数据加载器
        CONFIG, model_name="original_lstm"  # 传入配置和模型名称（用于保存文件）
    )

    # ==================== 步骤5：训练改良模型 ====================
    print("\n[步骤5] 训练改良LSTM模型...")  # 提示进度
    improved_history = train_model(
        improved_model, train_loader, val_loader, test_loader,  # 传入模型和数据加载器
        CONFIG, model_name="improved_lstm"  # 传入配置和模型名称
    )

    # ==================== 步骤6：量化对比分析 ====================
    print("\n[步骤6] 量化对比分析...")  # 提示进度
    # 打印对比表格，返回对比结果字典
    comparison = print_comparison_table(orig_history, improved_history)  # 传入两个模型的训练历史

    # ==================== 步骤7：生成可视化图表 ====================
    print("\n[步骤7] 生成可视化图表...")  # 提示进度
    # 画训练曲线对比图（损失+准确率）
    plot_training_curves(orig_history, improved_history, CONFIG['output_dir'])  # 2×2子图
    # 画学习率变化对比图
    plot_learning_rate_comparison(orig_history, improved_history, CONFIG['output_dir'])  # 学习率曲线
    # 画模型结构对比示意图
    plot_model_structure_comparison(CONFIG['output_dir'])  # 结构对比图

    # 保存对比结果到JSON文件
    # indent=2使JSON文件格式化，方便人工阅读
    with open(os.path.join(CONFIG['output_dir'], 'comparison_results.json'), 'w') as f:  # 打开文件
        json.dump(comparison, f, indent=2)  # 将对比结果字典写入JSON

    print("\n实验完成！所有结果已保存到:", CONFIG['output_dir'])  # 提示完成和结果目录

    return orig_history, improved_history, comparison  # 返回训练历史和对比结果，方便后续使用


# ==================== 程序入口 ====================
# __name__是Python内置变量，当文件被直接运行时值为"__main__"
# 当文件被import导入时值为模块名
# 这行代码的意思是："如果直接运行这个脚本，就执行main函数"
# 如果是import导入的，就不会自动运行，只提供函数和类的定义
if __name__ == "__main__":
    orig_history, improved_history, comparison = main()  # 调用主函数，启动完整实验流程
