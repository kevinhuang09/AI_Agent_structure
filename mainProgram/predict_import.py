import pandas as pd
import json
import pickle
import joblib
import os
import sys

# --- 處理路徑：確保能抓到 userPackage 與 MLProcess ---
current_dir = os.path.dirname(os.path.abspath(__file__))
parent = os.path.join(current_dir, "..")
if parent not in sys.path:
    sys.path.append(parent)

try:
    from userPackage.Package_Encode import EncodeAllFeatures
    from userPackage.LoadDataset import LoadDataset
    from MLProcess.Predict import Predict
except ImportError as e:
    print(f"匯入模組失敗，請檢查目錄結構: {e}")

# ================= 1. 參數與路徑設定 =================
data_name = 'HemoPi_1'
normalize_method = 'standard'

# 檔案路徑設定 (確保與 control.py 寫入的路徑一致)
input_fasta_path = "../data/test.fasta"  
scaler_path = f"../data/param/{data_name}_{normalize_method}Scaler.pkl"
json_path = f"../data/param/{data_name}_featureTypeDict.json"
train_f290_path = "../data/mlData/290/train_F290.csv"
model_dir = "../data/finalModel/"
output_dir = "../data/mlScore/"

# 模型清單
model_names = ['lightgbm_final']

# ================= 2. 輔助功能 =================
def get_feature_list(csv_path):
    # 讀取特徵清單
    df = pd.read_csv(csv_path, index_col=[0], nrows=0)
    features = [col for col in df.columns if col != 'y']
    return features

def fasta_to_model_input(fasta_dict, feat_list, nmlz_scaler_path, param_json_path):
    encodeObj = EncodeAllFeatures()
    encodeObj.dataEncodeSetup(b_loadJson=True, loadJsonPath=param_json_path)

    # 補齊 [0, 1, -1] 字典
    input_data_dict = {0: fasta_dict, 1: None, -1: None}
    
    raw_encode_df = encodeObj.dataEncodeOutPut(dataDict=input_data_dict)

    nmlz_df = encodeObj.dataNormalization(
        encodeTrainDf=None,
        encodeIndpDf=raw_encode_df,
        normalization='standard',
        loadNmlzScalerPklPath=nmlz_scaler_path,
        b_loadPkl=True
    )

    return nmlz_df[feat_list]

# ================= 3. 核心執行函式 (供 FastAPI 呼叫) =================
def run_prediction():
    """
    執行完整的預測流程並回傳結果清單
    """
    # A. 讀取 FASTA 檔案
    if not os.path.exists(input_fasta_path):
        print(f"錯誤：找不到檔案 {input_fasta_path}")
        return None

    ldObj = LoadDataset(minSeqLength=5)
    raw_fasta_dict = ldObj.readFasta(input_fasta_path)
    
    if not raw_fasta_dict:
        return None

    # 清洗序列
    my_seq_dict = {
        k: v.replace('-', '').replace(' ', '').upper() 
        for k, v in raw_fasta_dict.items() 
        if len(v.strip()) >= 5
    }

    if not my_seq_dict:
        return []

    # B. 特徵轉換
    try:
        features_290 = get_feature_list(train_f290_path)
        X_test = fasta_to_model_input(my_seq_dict, features_290, scaler_path, json_path)
    except Exception as e:
        print(f"特徵轉換失敗: {e}")
        return None

    # C. 載入模型
    loaded_models = []
    for m_name in model_names:
        full_model_path = os.path.join(model_dir, f"{m_name}.pkl")
        try:
            with open(full_model_path, 'rb') as f:
                model = joblib.load(f)
                loaded_models.append(model)
        except Exception as e:
            print(f"無法載入模型 {m_name}: {e}")

    if not loaded_models:
        return None

    # D. 執行預測
    X_test_with_y = X_test.copy()
    X_test_with_y['y'] = 0 
    
    pred_obj = Predict(dataX=X_test_with_y, modelList=loaded_models)
    _, prob_vectors = pred_obj.doPredict()

    # E. 整理結果表格
    results = pd.DataFrame(prob_vectors, index=model_names, columns=X_test.index).T
    results['Average_Score'] = results.mean(axis=1)
    results['Final_Label'] = results['Average_Score'].apply(
        lambda x: "neuropeptide" if x >= 0.5 else "non_neuropeptide"
    )

    # 存檔備份 (CSV)
    os.makedirs(output_dir, exist_ok=True)
    results.to_csv(os.path.join(output_dir, "last_web_predict.csv"))

    # --- 格式化回傳值 (轉為字典清單) ---
    final_output = []
    for idx, row in results.iterrows():
        final_output.append({
            "id": str(idx),
            "score": round(float(row['Average_Score']), 6),
            "label": str(row['Final_Label'])
        })
    
    return final_output

# ================= 4. 手機/本地測試用 =================
# if __name__ == "__main__":
#     print("手動執行預測測試...")
#     test_res = run_prediction()
#     if test_res:
#         for r in test_res:
#             print(f"ID: {r['id']} | Score: {r['score']} | Label: {r['label']}")
#     else:
#         print("預測失敗或無有效序列。")