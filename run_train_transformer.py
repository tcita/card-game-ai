import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import AI_algorithm.Trans as T

T.jsonfile_path = os.path.join(BASE, "AI_algorithm", "json", "data_Trans_fill_2m.jsonl")
T.trans_path = os.path.join(BASE, "trained", "transformer_move_predictor_6x3_v2.pth")

print("训练数据:", T.jsonfile_path)
print("模型保存:", T.trans_path)
T.train()
