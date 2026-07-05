import os
import torch
import torch.nn.functional as F
import ankh
import random

# ==========================================
# 實驗控制面板 (Experiment Configuration)
# ==========================================
MUTATION_RATIOS = [0.30, 0.40 , 0.50]  # 欲測試的序列突變比例
VARIANTS_PER_SEQ = 1  # 單一序列在單一突變率下，生成的變體數量
TEMPERATURE = 1.5  # Softmax 溫度參數，數值大於 1 可增加抽樣多樣性
TOP_K = 2  # 抽樣候選池大小，僅從機率最高的前 K 個氨基酸中抽樣

# 序列保護機制 (Terminus Protection)
ENABLE_TERMINUS_PROTECTION = True  # 是否開啟端點保護，避免改變關鍵的結構特徵
PROTECT_LEN = 1  # 若開啟，N 端與 C 端各自保護不被突變的最短長度

INPUT_FASTA = "../data/test_sequences.fasta"
OUTPUT_DIR = "../data/gent.fasta"
# ==========================================

def read_fasta(file_path):
    """
    讀取 FASTA 格式檔案，回傳字典格式。
    Key 為序列名稱，Value 為氨基酸序列字串。
    """
    sequences = {}
    with open(file_path, 'r') as f:
        name, seq = "", ""
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name:
                    sequences[name] = seq
                name = line[1:]
                seq = ""
            else:
                seq += line
        if name:
            sequences[name] = seq
    return sequences


def main():
    # ---------------------------------------------------------
    # 1. 環境初始化與隨機種子設定 (確保實驗可重現性)
    # ---------------------------------------------------------
    random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("正在載入 Ankh Base 模型與 Tokenizer...")
    model, tokenizer = ankh.load_base_model()
    model.eval().to(device)

    # ---------------------------------------------------------
    # 2. Mask Token 安全綁定 (T5 架構 Fallback 機制)
    # ---------------------------------------------------------
    # 使用 getattr 避免 IDE 靜態檢查報錯。
    # 若標準 mask_token 不存在，則自動降級使用 T5 架構預設的 <extra_id_0>
    mask_token = getattr(tokenizer, "mask_token", None)
    mask_token_id = getattr(tokenizer, "mask_token_id", None)

    if mask_token is None or mask_token_id is None:
        mask_token = "<extra_id_0>"
        mask_token_id = tokenizer.convert_tokens_to_ids(mask_token)
        if mask_token_id == getattr(tokenizer, "unk_token_id", None):
            raise ValueError("嚴重錯誤：無法於 Tokenizer 中找到標準 mask_token 或 <extra_id_0>。")

    print(f"成功綁定 Mask Token: '{mask_token}' (ID: {mask_token_id})")

    # ---------------------------------------------------------
    # 3. 預先計算 20 種標準氨基酸的特徵向量 (效能優化)
    # ---------------------------------------------------------
    standard_aas = list("ACDEFGHIKLMNPQRSTVWY")
    print("正在預先計算並正規化 20 種標準氨基酸之特徵矩陣...")

    aa_tensor_list = []
    for aa in standard_aas:
        # 將氨基酸獨立編碼以取得其基準特徵
        inputs = tokenizer([aa], is_split_into_words=True, add_special_tokens=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        # 將 Tensor 移至 CPU 並轉為 list，避免 Tokenizer API 處理 GPU Tensor 時發生非預期錯誤
        input_ids_single = inputs['input_ids'][0].cpu().tolist()
        tokens_single = tokenizer.convert_ids_to_tokens(input_ids_single)

        # 篩選出非特殊符號的索引位置
        non_special_idxs = [i for i, t in enumerate(tokens_single) if t not in tokenizer.all_special_tokens]

        # Subword Mean Pooling：若罕見氨基酸被切分為多個 subtoken，取其平均值以保留完整特徵
        subtoken_vecs = outputs.last_hidden_state[0, non_special_idxs, :]
        aa_tensor_list.append(subtoken_vecs.mean(dim=0).detach())

    # 將串列堆疊為矩陣，並強制轉換為 float32，確保後續矩陣相乘時型態一致
    aa_tensor_matrix = torch.stack(aa_tensor_list).to(device).float()

    # L2 正規化：為後續的 Cosine Similarity (內積加速) 做準備
    aa_tensor_matrix = F.normalize(aa_tensor_matrix, p=2, dim=1)

    pos_sequences = read_fasta(INPUT_FASTA)

    # ---------------------------------------------------------
    # 4. 參數網格搜索與資料擴增主迴圈
    # ---------------------------------------------------------
    for ratio in MUTATION_RATIOS:
        pct_str = int(ratio * 100)
        print(f"\n=====================================")
        print(f"開始執行擴增實驗：目標突變率 {pct_str}%")
        print(f"=====================================")

        new_candidates = {}
        output_file = os.path.join(OUTPUT_DIR, f"ankh_ratio_{pct_str}pct.fasta")

        for seq_name, seq in pos_sequences.items():
            L = len(seq)
            current_mutations = max(1, int(L * ratio))

            # 決定可進行 Mask 替換的有效索引區間
            if ENABLE_TERMINUS_PROTECTION:
                safe_start = min(PROTECT_LEN, L // 3)
                safe_end = L - safe_start
            else:
                safe_start = 0
                safe_end = L

            available_indices = list(range(safe_start, safe_end))
            if not available_indices:
                continue

            if current_mutations > len(available_indices):
                current_mutations = len(available_indices)

            for variant_idx in range(VARIANTS_PER_SEQ):
                seq_list = list(seq)
                mask_indices = random.sample(available_indices, current_mutations)

                for idx in mask_indices:
                    seq_list[idx] = mask_token

                # 取得未轉換裝置的原生 BatchEncoding 物件，以保留內部映射方法
                inputs_encoding = tokenizer(seq_list, is_split_into_words=True, add_special_tokens=True,
                                            return_tensors="pt")

                # 建立模型輸入位置與原始序列位置的映射表 (防錯核心機制)
                try:
                    # 優先嘗試使用官方支援的 word_ids() API
                    modelpos_to_orig = inputs_encoding.word_ids(batch_index=0)
                except AttributeError:
                    modelpos_to_orig = None

                if modelpos_to_orig is None:
                    # Fallback 機制：手動比對與映射 (需確保輸入為 CPU list)
                    token_strs = tokenizer.convert_ids_to_tokens(inputs_encoding['input_ids'][0].cpu().tolist())
                    modelpos_to_orig = []
                    orig_cursor = 0
                    for t in token_strs:
                        if t in tokenizer.all_special_tokens:
                            modelpos_to_orig.append(None)
                        else:
                            modelpos_to_orig.append(orig_cursor)
                            orig_cursor += 1

                # 映射表安全建立後，將所有輸入張量移至模型所在裝置
                inputs = {k: v.to(device) for k, v in inputs_encoding.items()}

                with torch.no_grad():
                    outputs = model(**inputs)

                embeddings = outputs.last_hidden_state[0]
                input_ids = inputs['input_ids'][0]

                # 找出所有 Mask Token 在模型輸出張量中的索引位置
                model_mask_positions = (input_ids == mask_token_id).nonzero(as_tuple=True)[0].tolist()

                new_seq_list = list(seq)

                for m_pos in model_mask_positions:
                    # 取出目標 Mask 的隱藏層向量，強制型態轉換以防型態不匹配
                    mask_vector = embeddings[m_pos, :].to(device).float()
                    mask_vector = F.normalize(mask_vector, p=2, dim=0)

                    # 透過矩陣乘法計算此位置向量與 20 種氨基酸向量的餘弦相似度
                    scores_tensor = torch.matmul(aa_tensor_matrix, mask_vector)

                    # 套用溫度係數並轉換為機率分佈
                    scaled_scores = scores_tensor / TEMPERATURE
                    probabilities = F.softmax(scaled_scores, dim=0)
                    topk_probs, topk_indices = torch.topk(probabilities, TOP_K)

                    # 機率重新歸一化，並加上 1e-12 的 Epsilon 進行除零防護 (Division by Zero Protection)
                    topk_probs = topk_probs / (topk_probs.sum() + 1e-12)

                    # 依據計算出的機率分佈進行多項式抽樣 (Multinomial Sampling)
                    sampled_idx = torch.multinomial(topk_probs, 1).item()
                    best_aa = standard_aas[topk_indices[sampled_idx].item()]

                    # 透過映射表尋找該 Mask 在原始序列中的真實位置並進行回填
                    orig_idx = modelpos_to_orig[m_pos]
                    if orig_idx is not None:
                        new_seq_list[orig_idx] = best_aa

                new_seq_str = "".join(new_seq_list)

                # 若生成的序列與原始序列不同，則存入變體字典中
                if new_seq_str != seq:
                    new_candidates[f"{seq_name}_v{variant_idx + 1}_R{pct_str}"] = new_seq_str

        # 將該突變率下生成的所有變體寫入對應的 FASTA 檔案
        with open(output_file, "w") as f:
            for name, s in new_candidates.items():
                f.write(f">{name}\n{s}\n")

        print(f"處理完成：{pct_str}% 突變率共成功生成 {len(new_candidates)} 條有效變體。")


if __name__ == "__main__":
    main()