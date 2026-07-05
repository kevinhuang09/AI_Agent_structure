import pandas as pd
import json
import pickle
import joblib
import os
import sys

# 處理路徑：確保能抓到 userPackage 與 MLProcess
current_dir = os.path.dirname(os.path.abspath(__file__))
parent = os.path.join(current_dir, "..")
sys.path.append(parent)

from userPackage.Package_Encode import EncodeAllFeatures
from userPackage.LoadDataset import LoadDataset # 導入讀取工具
from MLProcess.Predict import Predict

# ================= 1. 參數與路徑設定 =================
data_name = 'HemoPi_1'
normalize_method = 'standard'

# 檔案路徑設定
input_fasta_path = "../data/test_sequences.fasta"  # 請確保檔案存在於此路徑
scaler_path = f"../data/param/{data_name}_{normalize_method}Scaler.pkl"
json_path = f"../data/param/{data_name}_featureTypeDict.json"
train_f290_path = "../data/mlData/290/train_F290.csv"
model_dir = "../data/finalModel/"
output_dir = "../data/mlScore/"

# 模型清單
model_names = ['lightgbm_final']

# ================= 2. 輔助功能 =================
def get_feature_list(csv_path):
    print(f"正在從 {csv_path} 讀取特徵清單...")
    df = pd.read_csv(csv_path, index_col=[0], nrows=0)
    features = [col for col in df.columns if col != 'y']
    return features

# ================= 3. 核心功能 =================
def fasta_to_model_input(fasta_dict, feat_list, nmlz_scaler_path, param_json_path):
    encodeObj = EncodeAllFeatures()
    encodeObj.dataEncodeSetup(b_loadJson=True, loadJsonPath=param_json_path)

    # 補齊 [0, 1, -1] 字典以避免 Package_Encode 報錯
    input_data_dict = {0: fasta_dict, 1: None, -1: None}
    
    raw_encode_df = encodeObj.dataEncodeOutPut(dataDict=input_data_dict)

    nmlz_df = encodeObj.dataNormalization(
        encodeTrainDf=None,
        encodeIndpDf=raw_encode_df,
        normalization='standard',
        loadNmlzScalerPklPath=nmlz_scaler_path,
        b_loadPkl=True
    )

    final_input_df = nmlz_df[feat_list]
    return final_input_df

# ================= 4. 主要執行程序 =================
def main():
    # A. 讀取 FASTA 檔案並清洗序列
    print(f"正在從 FASTA 讀取資料: {input_fasta_path}")
    ldObj = LoadDataset(minSeqLength=5)
    raw_fasta_dict = ldObj.readFasta(input_fasta_path)
    
    if not raw_fasta_dict:
        print(f"錯誤：讀取失敗，請確認檔案路徑: {input_fasta_path}")
        return

    # 轉換、過濾與清洗 (移除 '-' 並轉大寫)
    my_seq_dict = {
        k: v.replace('-', '').upper() 
        for k, v in raw_fasta_dict.items() 
        if len(v) >= 5
    }
    print(f"成功載入 {len(my_seq_dict)} 條有效序列。")

    # B. 取得特徵清單並轉換資料
    try:
        features_290 = get_feature_list(train_f290_path)
        X_test = fasta_to_model_input(my_seq_dict, features_290, scaler_path, json_path)
    except Exception as e:
        print(f"特徵轉換失敗: {e}")
        return

    # C. 載入模型並預測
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
        print("沒有成功載入任何模型，終止預測。")
        return

    # 執行預測
    X_test_with_y = X_test.copy()
    X_test_with_y['y'] = 0 
    
    pred_obj = Predict(dataX=X_test_with_y, modelList=loaded_models)
    _, prob_vectors = pred_obj.doPredict()

    # D. 整理結果表格與判定文字
    results = pd.DataFrame(prob_vectors, index=model_names, columns=X_test.index).T
    results['Average_Score'] = results.mean(axis=1)
    
    # 判定分類與文字
    results['Final_Prediction'] = (results['Average_Score'] >= 0.5).astype(int)
    results['Final_Label'] = results['Average_Score'].apply(
        lambda x: "neuropeptide" if x >= 0.5 else "non_neuropeptide"
    )

    # E. 輸出結果
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "final_prediction_results.csv")
    results.to_csv(save_path)

    print("\n" + "="*60)
    print(f"預測任務完成！")
    print(f"結果已儲存至: {save_path}")
    print("="*60)
    print(results[['Average_Score', 'Final_Label']])
    print("="*60)

if __name__ == "__main__":
    main()