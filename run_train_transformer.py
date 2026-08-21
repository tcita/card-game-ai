import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import AI_algorithm.Trans as T

T.jsonfile_path = os.path.join(BASE, "AI_algorithm", "json", "data_Trans_fill.jsonl")
T.trans_path = os.path.join(BASE, "trained", "transformer_move_predictor_6x3_v2.pth")
T.permute_b = True
T.log_path = os.path.join(BASE, "training.log")

print("训练数据:", T.jsonfile_path)
print("模型保存:", T.trans_path)
print("置换增强:", T.permute_b)
print("训练日志:", T.log_path)
T.train()
